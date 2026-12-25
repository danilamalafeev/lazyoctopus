// Wave 8 Track 2 (w8_narrow_mpp): M=8 narrow MPP matmul2d path for batched decode.
// Metal 4.1 required (metal::int2b_format). Compiled at runtime by bonsai2_llm as a
// separate library; if unavailable the engine falls back to the scalar M=8 GEMV.
//
// Arithmetic: X (half, device) x W (exact ternary packed -> int2b_format threadgroup
// tile, 1 KB) -> FP32 cooperative accumulator. Per-g128-group weight scale S[n,g] is
// applied in the FP32 epilogue (acc_g * S[n,g] accumulated across groups). This keeps
// the single-layout Base-243 / 2bit_g128 weights, performs NO weight quantization
// (trits are exact {-1,0,1}), and has no half weight-rounding (more accurate than the
// FP16 scaled-weight tile path); differences vs the scalar M=8 kernel are FP32
// accumulation-order / 1-ULP near-ties only.
//
// v1 2-bit SWAR weights -> linear int2b codes via a 1 KB 256-entry spread LUT
//    (code map: d=trit+1 in {0,1,2} -> int2 two's complement {3,0,1}).
// v2 Base-243 weights -> linear int2b via a 512 B 256-entry 10-bit code LUT.
//
// Geometry: BM=8, BN=32, BK=128, NSG=2 (64 threads), grid (N/32, 1, 1).
// Row-mapped unpack: 2 threads/row (v1: one uint4 load -> 4 spread words + uint4 store;
// v2: q=0 bytes 0..15 -> chunks 0..3, q=1 bytes 12..23+tail -> chunks 4..7).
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

// v2 chunk decode from a 16-byte window at byte offset OFF + tail bytes 24,25
template <int CI, int OFF>
inline uint n_v2_chunk_win(uint w0, uint w1, uint w2, uint w3, uint tail, device const ushort* lut2) {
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

template <int FMT>
inline void narrow_int2_impl(
    device const half* X, device const uchar* Wraw, device const ushort* WB,
    device const half* S, device half* Y, device const uint* lut1, device const ushort* lut2,
    constant Q35NarrowParams& p, threadgroup uchar* Braw, uint tid, uint2 tg
) {
    constexpr int BM = 8, BN = 32, BK = 128, NSG = 2;
    const uint K = p.K, ng = p.ng, N = p.N, M = p.M;
    const uint n0 = uint(tg.x) * BN;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
    auto tB = tensor<threadgroup metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        Braw, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA0 = tA.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    constexpr int CAP = 16;
    float outv[CAP];
    uint nco[CAP], mco[CAP];
    bool val[CAP];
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
    threadgroup uint* Bw = reinterpret_cast<threadgroup uint*>(Braw);
    const uint row = tid >> 1, q = tid & 1u;
    const ulong wr = ulong(n0 + row);
    for (uint g = 0u; g < ng; ++g) {
        if constexpr (FMT == 0) {
            device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
            const uint4 uu = *reinterpret_cast<device const uint4*>(W32 + wr * (K / 16u) + ulong(g) * 8u + q * 4u);
            const uint4 oo = uint4(n_v1_spread(uu.x, lut1), n_v1_spread(uu.y, lut1),
                                   n_v1_spread(uu.z, lut1), n_v1_spread(uu.w, lut1));
            *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + q * 4u) = oo;
        } else {
            device const uint* wsrc = reinterpret_cast<device const uint*>(Wraw + (wr * ng + g) * 24u);
            const uint tail = uint(WB[wr * ng + g]);
            if (q == 0u) {
                const uint a0 = wsrc[0], a1 = wsrc[1], a2 = wsrc[2], a3 = wsrc[3];
                const uint4 d0 = uint4(
                    n_v2_chunk_win<0, 0>(a0, a1, a2, a3, tail, lut2),
                    n_v2_chunk_win<1, 0>(a0, a1, a2, a3, tail, lut2),
                    n_v2_chunk_win<2, 0>(a0, a1, a2, a3, tail, lut2),
                    n_v2_chunk_win<3, 0>(a0, a1, a2, a3, tail, lut2));
                *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u) = d0;
            } else {
                const uint b0 = wsrc[3], b1 = wsrc[4], b2 = wsrc[5];
                const uint4 d1 = uint4(
                    n_v2_chunk_win<4, 12>(b0, b1, b2, 0u, tail, lut2),
                    n_v2_chunk_win<5, 12>(b0, b1, b2, 0u, tail, lut2),
                    n_v2_chunk_win<6, 12>(b0, b1, b2, 0u, tail, lut2),
                    n_v2_chunk_win<7, 12>(b0, b1, b2, 0u, tail, lut2));
                *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + 4u) = d1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int(g * 128u), 0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                const float s = float(S[ulong(nco[i]) * ng + g]);
                outv[i] = fma(acc[i], s, outv[i]);
                acc[i] = 0.0f;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < CAP; ++i) {
        if (i < acc.get_capacity() && val[i]) {
            if (nco[i] < N && mco[i] < M) Y[ulong(mco[i]) * N + ulong(nco[i])] = half(outv[i]);
        }
    }
}

kernel void q35_narrow_v1_int2_m8(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]],
    device const ushort* lut2 [[buffer(6)]], constant Q35NarrowParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uchar Braw[32 * 128 / 4 + 64];
    narrow_int2_impl<0>(X, Wraw, WB, S, Y, lut1, lut2, p, Braw, tid, tg);
}

kernel void q35_narrow_v2_int2_m8(
    device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]],
    device const ushort* lut2 [[buffer(6)]], constant Q35NarrowParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup uchar Braw[32 * 128 / 4 + 64];
    narrow_int2_impl<1>(X, Wraw, WB, S, Y, lut1, lut2, p, Braw, tid, tg);
}
