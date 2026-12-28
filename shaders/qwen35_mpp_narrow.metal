// Wave 8 Track 2 + Wave 9 Track 1 (w9_narrow_mpp_opt): narrow MPP matmul2d path
// for batched decode (M=5..8). Metal 4.1 required (metal::int2b_format).
//
// Arithmetic: X (half, device) x W (exact ternary packed -> int2b_format threadgroup
// tile, 1 KB) -> FP32 cooperative accumulator. Per-g128-group weight scale S[n,g] is
// staged in threadgroup float S_tg[2][32] and applied in the FP32 epilogue.
//
// H1a optimizations:
//   - Ping-pong double-buffered Braw[2][1088] + S_tg[2][32] (~2.4 KB TG, 1 barrier/group)
//   - Coalesced 32-load per-group scale staging (vs 256 uncoalesced reads in acc loop)
//   - Base-243 v2 unpack overhaul: branchless 12-byte load/LUT per lane, simd_shuffle_xor
//     for c12 across q=0/1, 26 vs 32 LUT lookups/row, pure 32-bit shifts/ORs.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q35NarrowParams { uint M, N, K, ng; };

inline uint n_v1_spread(uint u, device const uint* lut1) {
    const uchar4 b = as_type<uchar4>(u);
    return lut1[b.x] | (lut1[b.y] << 2) | (lut1[b.z] << 4) | (lut1[b.w] << 6);
}

template <int FMT>
inline void narrow_unpack_group(
    device const uchar* Wraw, device const ushort* WB, device const half* S,
    device const uint* lut1, device const ushort* lut2,
    uint K, uint ng, ulong wr, uint g, uint row, uint q,
    threadgroup uint* Bw, threadgroup float* S_tg
) {
    if constexpr (FMT == 0) {
        if (q == 0u) S_tg[row] = float(S[wr * ng + g]);
        device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
        const uint4 uu = *reinterpret_cast<device const uint4*>(W32 + wr * (K / 16u) + ulong(g) * 8u + q * 4u);
        const uint4 oo = uint4(n_v1_spread(uu.x, lut1), n_v1_spread(uu.y, lut1),
                               n_v1_spread(uu.z, lut1), n_v1_spread(uu.w, lut1));
        *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + q * 4u) = oo;
    } else {
        device const uint* ws = reinterpret_cast<device const uint*>(Wraw + (wr * ng + g) * 24u) + q * 3u;
        const uchar4 b0 = as_type<uchar4>(ws[0]);
        const uchar4 b1 = as_type<uchar4>(ws[1]);
        const uchar4 b2 = as_type<uchar4>(ws[2]);
        const uint u0  = uint(lut2[b0.x]);
        const uint u1  = uint(lut2[b0.y]);
        const uint u2  = uint(lut2[b0.z]);
        const uint u3  = uint(lut2[b0.w]);
        const uint u4  = uint(lut2[b1.x]);
        const uint u5  = uint(lut2[b1.y]);
        const uint u6  = uint(lut2[b1.z]);
        const uint u7  = uint(lut2[b1.w]);
        const uint u8  = uint(lut2[b2.x]);
        const uint u9  = uint(lut2[b2.y]);
        const uint u10 = uint(lut2[b2.z]);
        const uint u11 = uint(lut2[b2.w]);
        const uint c12 = simd_shuffle_xor(u0, 1);
        uint4 d;
        if (q == 0u) {
            S_tg[row] = float(S[wr * ng + g]);
            d = uint4(
                u0 | (u1 << 10u) | (u2 << 20u) | (u3 << 30u),
                (u3 >> 2u) | (u4 << 8u) | (u5 << 18u) | (u6 << 28u),
                (u6 >> 4u) | (u7 << 6u) | (u8 << 16u) | (u9 << 26u),
                (u9 >> 6u) | (u10 << 4u) | (u11 << 14u) | (c12 << 24u));
        } else {
            const uint tail = uint(WB[wr * ng + g]);
            const uint u12 = uint(lut2[tail & 0xffu]);
            const uint u13 = uint(lut2[tail >> 8u]);
            d = uint4(
                (u0 >> 8u) | (u1 << 2u) | (u2 << 12u) | (u3 << 22u),
                u4 | (u5 << 10u) | (u6 << 20u) | (u7 << 30u),
                (u7 >> 2u) | (u8 << 8u) | (u9 << 18u) | (u10 << 28u),
                (u10 >> 4u) | (u11 << 6u) | (u12 << 16u) | (u13 << 26u));
        }
        *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + q * 4u) = d;
    }
}

template <int FMT, bool LM, int BM = 8, int BN = 32, int NSG = 2, uint BRAW_STRIDE = 272>
inline void narrow_int2_impl(
    device const half* X, device const uchar* Wraw, device const ushort* WB,
    device const half* S, device half* Y, device float* tv, device uint* ti,
    device const uint* lut1, device const ushort* lut2,
    constant Q35NarrowParams& p, threadgroup uint (*Braw)[BRAW_STRIDE], threadgroup float (*S_tg)[BN],
    uint tid, uint2 tg
) {
    constexpr int BK = 128;
    const uint K = p.K, ng = p.ng, N = p.N, M = p.M;
    const uint n0 = uint(tg.x) * uint(BN);
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
    auto tB0 = tensor<threadgroup metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        reinterpret_cast<threadgroup uchar*>(Braw[0]), dextents<int32_t, 2>(BK, BN));
    auto tB1 = tensor<threadgroup metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        reinterpret_cast<threadgroup uchar*>(Braw[1]), dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA0 = tA.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    constexpr int CAP = (BM <= 8 && BN <= 32) ? 16 : 32;
    float outv[CAP];
    uint lnco[CAP], mco[CAP];
    bool val[CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAP; ++i) {
        val[i] = false; outv[i] = 0.0f; lnco[i] = 0u; mco[i] = 0u;
        if (i < acc.get_capacity()) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                lnco[i] = uint(idx[0]);
                mco[i] = uint(idx[1]);
                val[i] = true;
            }
            acc[i] = 0.0f;
        }
    }
    threadgroup uint* Bw0 = Braw[0];
    threadgroup uint* Bw1 = Braw[1];
    const uint row = tid >> 1, q = tid & 1u;
    const ulong wr = ulong(n0 + row);

    narrow_unpack_group<FMT>(Wraw, WB, S, lut1, lut2, K, ng, wr, 0u, row, q, Bw0, S_tg[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g = 0u;
    for (; g + 1u < ng; g += 2u) {
        narrow_unpack_group<FMT>(Wraw, WB, S, lut1, lut2, K, ng, wr, g + 1u, row, q, Bw1, S_tg[1]);
        auto mA_g0 = tA.slice(int(g * 128u), 0);
        op.run(mA_g0, tB0, acc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                outv[i] = fma(acc[i], S_tg[0][lnco[i]], outv[i]);
                acc[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (g + 2u < ng) {
            narrow_unpack_group<FMT>(Wraw, WB, S, lut1, lut2, K, ng, wr, g + 2u, row, q, Bw0, S_tg[0]);
        }
        auto mA_g1 = tA.slice(int((g + 1u) * 128u), 0);
        op.run(mA_g1, tB1, acc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                outv[i] = fma(acc[i], S_tg[1][lnco[i]], outv[i]);
                acc[i] = 0.0f;
            }
        }
        if (g + 2u < ng) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (g < ng) {
        auto mA_last = tA.slice(int(g * 128u), 0);
        op.run(mA_last, tB0, acc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                outv[i] = fma(acc[i], S_tg[0][lnco[i]], outv[i]);
                acc[i] = 0.0f;
            }
        }
    }
    if constexpr (!LM) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                const uint n = n0 + lnco[i];
                if (n < N && mco[i] < M) Y[ulong(mco[i]) * N + ulong(n)] = half(outv[i]);
            }
        }
    } else {
        // H1c + W9-5: fused per-TG argmax over BN vocab rows, reusing Braw[0..1]
        // (2*272*4=2176 B >= 16*32*4 B; 2*528*4=4224 B >= 16*64*4 B).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* Y_tg = reinterpret_cast<threadgroup float*>(&Braw[0][0]);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                const uint r = lnco[i], m = mco[i];
                if (m < uint(BM) && r < uint(BN)) {
                    Y_tg[m * uint(BN) + r] = (n0 + r < N) ? outv[i] : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint TPR = uint((NSG * 32) / BM);
        constexpr uint EPR = uint(BN) / TPR;
        const uint m = tid / TPR, k = tid % TPR, r0 = k * EPR;
        float bv = Y_tg[m * uint(BN) + r0];
        uint bi = n0 + r0;
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < EPR; ++j) {
            const float v = Y_tg[m * uint(BN) + r0 + j];
            const uint idx = n0 + r0 + j;
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        #pragma clang loop unroll(full)
        for (uint off = TPR >> 1; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (k == 0u && m < M) {
            const uint ntgs = (N + uint(BN) - 1u) / uint(BN);
            tv[ulong(m) * ntgs + tg.x] = bv;
            ti[ulong(m) * ntgs + tg.x] = bi;
        }
    }
}

kernel void q35_narrow_v1_int2_m8(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]],
    device const ushort* lut2 [[buffer(6)]], constant Q35NarrowParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<0, false>(X, Wraw, WB, S, Y, nullptr, nullptr, lut1, lut2, p, Braw, S_tg, tid, tg);
}

kernel void q35_narrow_v2_int2_m8(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]],
    device const ushort* lut2 [[buffer(6)]], constant Q35NarrowParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<1, false>(X, Wraw, WB, S, Y, nullptr, nullptr, lut1, lut2, p, Braw, S_tg, tid, tg);
}

kernel void q35_narrow_v1_int2_lm_m8(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* tv [[buffer(4)]], device uint* ti [[buffer(5)]],
    device const uint* lut1 [[buffer(6)]], device const ushort* lut2 [[buffer(7)]],
    constant Q35NarrowParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<0, true>(X, Wraw, WB, S, nullptr, tv, ti, lut1, lut2, p, Braw, S_tg, tid, tg);
}

kernel void q35_narrow_v2_int2_lm_m8(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* tv [[buffer(4)]], device uint* ti [[buffer(5)]],
    device const uint* lut1 [[buffer(6)]], device const ushort* lut2 [[buffer(7)]],
    constant Q35NarrowParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<1, true>(X, Wraw, WB, S, nullptr, tv, ti, lut1, lut2, p, Braw, S_tg, tid, tg);
}

// W9-5: BM=16 native M5 Pro MMA tile (M=9..16), BN=32 / NSG=2 (64T, ~2.4 KB TG)
kernel void q35_narrow_v1_int2_m16(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]],
    device const ushort* lut2 [[buffer(6)]], constant Q35NarrowParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<0, false, 16, 32, 2, 272>(X, Wraw, WB, S, Y, nullptr, nullptr, lut1, lut2, p, Braw, S_tg, tid, tg);
}

kernel void q35_narrow_v2_int2_m16(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]],
    device const ushort* lut2 [[buffer(6)]], constant Q35NarrowParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<1, false, 16, 32, 2, 272>(X, Wraw, WB, S, Y, nullptr, nullptr, lut1, lut2, p, Braw, S_tg, tid, tg);
}

kernel void q35_narrow_v1_int2_lm_m16(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* tv [[buffer(4)]], device uint* ti [[buffer(5)]],
    device const uint* lut1 [[buffer(6)]], device const ushort* lut2 [[buffer(7)]],
    constant Q35NarrowParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<0, true, 16, 32, 2, 272>(X, Wraw, WB, S, nullptr, tv, ti, lut1, lut2, p, Braw, S_tg, tid, tg);
}

kernel void q35_narrow_v2_int2_lm_m16(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* tv [[buffer(4)]], device uint* ti [[buffer(5)]],
    device const uint* lut1 [[buffer(6)]], device const ushort* lut2 [[buffer(7)]],
    constant Q35NarrowParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uint Braw[2][272];
    threadgroup float S_tg[2][32];
    narrow_int2_impl<1, true, 16, 32, 2, 272>(X, Wraw, WB, S, nullptr, tv, ti, lut1, lut2, p, Braw, S_tg, tid, tg);
}
