#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q35LinearParams { uint M, N, K, num_g; };

template <int BM, int BN, int BK>
inline void q35_g128_otf_impl(
    device half* X, device const uint4* W, device const half* S, device half* Y,
    constant Q35LinearParams& p, threadgroup half* B_tg, uint tid, uint2 tgid
) {
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        B_tg, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY  = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint ng = p.num_g;
    const uint row = tid >> 1, hi = tid & 1u, g_row = uint(n0) + row;
    const bool valid_row = (g_row < p.N);
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(B_tg + row * uint(BK) + hi * 64u);
    for (uint g = 0u; g < ng; ++g) {
        if (valid_row) {
            const uint4 raw = W[ulong(g_row) * (ng * 2u) + g * 2u + hi];
            const half  sc  = S[ulong(g_row) * ng + g];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = raw[c];
                dst4[c * 4u + 0u] = (half4(as_type<uchar4>((u >> 0u) & 0x03030303u)) - 1.0h) * sc;
                dst4[c * 4u + 1u] = (half4(as_type<uchar4>((u >> 2u) & 0x03030303u)) - 1.0h) * sc;
                dst4[c * 4u + 2u] = (half4(as_type<uchar4>((u >> 4u) & 0x03030303u)) - 1.0h) * sc;
                dst4[c * 4u + 3u] = (half4(as_type<uchar4>((u >> 6u) & 0x03030303u)) - 1.0h) * sc;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int(g * 128u), m0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

// BK=256 variant with BN=32: MPP counts 2x the B_tg array toward threadgroupMemoryLength,
// so BN*BK <= 8192 is the real cap (64*128 baseline; 128*128 -> 64 KB FAIL; 64*256 -> 64 KB FAIL).
// B_tg[32*256] half = 16 KB array (32 KB MPP total, exact budget). Each 256-K tile unpacks TWO g128
// groups; 4 threads/row (row=tid>>2, h=(tid>>1)&1, hi=tid&1), 16 half4 each. BM=256/BN=32 keeps
// 64 accum floats/thread (same as BM=128/BN=64) while halving barrier pairs and unpack work.
// Host guarantees even ng and dispatches BM=256 for M multiples of 256.
template <int BM>
inline void q35_g128_otf_impl_bk256(
    device half* X, device const uint4* W, device const half* S, device half* Y,
    constant Q35LinearParams& p, threadgroup half* B_tg, uint tid, uint2 tgid
) {
    constexpr int BN = 32;
    constexpr int BK = 256;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        B_tg, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY  = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const uint ng = p.num_g;
    const uint ntiles = ng >> 1;
    const uint row = tid >> 2, q = tid & 3u, hi = q & 1u, h = q >> 1;
    const uint g_row = uint(n0) + row;
    const bool valid_row = (g_row < p.N);
    threadgroup half4* d = reinterpret_cast<threadgroup half4*>(B_tg + row * uint(BK) + h * 128u + hi * 64u);
    for (uint t = 0u; t < ntiles; ++t) {
        if (valid_row) {
            const uint g = t * 2u + h;
            const uint4 raw = W[ulong(g_row) * (ng * 2u) + g * 2u + hi];
            const half  sc  = S[ulong(g_row) * ng + g];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = raw[c];
                d[c * 4u + 0u] = (half4(as_type<uchar4>((u >> 0u) & 0x03030303u)) - 1.0h) * sc;
                d[c * 4u + 1u] = (half4(as_type<uchar4>((u >> 2u) & 0x03030303u)) - 1.0h) * sc;
                d[c * 4u + 2u] = (half4(as_type<uchar4>((u >> 4u) & 0x03030303u)) - 1.0h) * sc;
                d[c * 4u + 3u] = (half4(as_type<uchar4>((u >> 6u) & 0x03030303u)) - 1.0h) * sc;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) d[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int(t * 256u), m0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

kernel void q35_g128_mpp_bm128_bk256(device half* X[[buffer(0)]], device const uint4* W[[buffer(1)]],
    device const half* S[[buffer(2)]], device half* Y[[buffer(3)]], constant Q35LinearParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup half B_tg[32 * 256];  // 16 KB array (32 KB MPP total)
    q35_g128_otf_impl_bk256<128>(X, W, S, Y, p, B_tg, tid, tg);
}

kernel void q35_g128_mpp_bm256_bk256(device half* X[[buffer(0)]], device const uint4* W[[buffer(1)]],
    device const half* S[[buffer(2)]], device half* Y[[buffer(3)]], constant Q35LinearParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup half B_tg[32 * 256];  // 16 KB array (32 KB MPP total)
    q35_g128_otf_impl_bk256<256>(X, W, S, Y, p, B_tg, tid, tg);
}

template <int BN, int BK>
inline void q35_g128_otf_pair_impl(
    device half* X, device const uint4* W, device const half* S, device half* Y,
    constant Q35LinearParams& p, threadgroup half* B_tg, uint tid, uint2 tgid
) {
    constexpr int BM = 128;
    const int m0 = int(tgid.y * 256u);
    const int m1 = m0 + BM;
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    const bool has1 = (m1 < int(p.M));
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        B_tg, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY0 = tY.slice(n0, m0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    const uint ng = p.num_g;
    // BN=32 rows x BK=128 cols unpacked by 128 threads: 4 threads per row (quarter-row = 32 halves = 8 half4).
    const uint row = tid >> 2, q = tid & 3u, g_row = uint(n0) + row;
    const bool valid_row = (g_row < p.N);
    const bool hi_half = (q & 1u) != 0u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(B_tg + row * uint(BK) + q * 32u);
    for (uint g = 0u; g < ng; ++g) {
        if (valid_row) {
            const uint4 raw = W[ulong(g_row) * (ng * 2u) + g * 2u + (q >> 1)];
            const half  sc  = S[ulong(g_row) * ng + g];
            const uint u0 = hi_half ? raw[2] : raw[0];
            const uint u1 = hi_half ? raw[3] : raw[1];
            dst4[0] = (half4(as_type<uchar4>((u0 >> 0u) & 0x03030303u)) - 1.0h) * sc;
            dst4[1] = (half4(as_type<uchar4>((u0 >> 2u) & 0x03030303u)) - 1.0h) * sc;
            dst4[2] = (half4(as_type<uchar4>((u0 >> 4u) & 0x03030303u)) - 1.0h) * sc;
            dst4[3] = (half4(as_type<uchar4>((u0 >> 6u) & 0x03030303u)) - 1.0h) * sc;
            dst4[4] = (half4(as_type<uchar4>((u1 >> 0u) & 0x03030303u)) - 1.0h) * sc;
            dst4[5] = (half4(as_type<uchar4>((u1 >> 2u) & 0x03030303u)) - 1.0h) * sc;
            dst4[6] = (half4(as_type<uchar4>((u1 >> 4u) & 0x03030303u)) - 1.0h) * sc;
            dst4[7] = (half4(as_type<uchar4>((u1 >> 6u) & 0x03030303u)) - 1.0h) * sc;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int(g * 128u), m0);
        op.run(mA, tB, acc0);
        if (has1) {
            auto mA_hi = tA.slice(int(g * 128u), m1);
            op.run(mA_hi, tB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) out_h[i] = half(acc0[i]);
    out_h.store(mY0);
    if (has1) {
        auto mY1 = tY.slice(n0, m1);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i)
            if (acc1.is_valid_element(i)) out_h[i] = half(acc1[i]);
        out_h.store(mY1);
    }
}

kernel void q35_g128_mpp_bm256(device half* X[[buffer(0)]], device const uint4* W[[buffer(1)]],
    device const half* S[[buffer(2)]], device half* Y[[buffer(3)]], constant Q35LinearParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup half B_tg[32 * 128];  // 8 KB: one weight tile shared by two 128x32 accumulators
    q35_g128_otf_pair_impl<32, 128>(X, W, S, Y, p, B_tg, tid, tg);
}

kernel void q35_g128_mpp_bm32(device half* X[[buffer(0)]], device const uint4* W[[buffer(1)]],
    device const half* S[[buffer(2)]], device half* Y[[buffer(3)]], constant Q35LinearParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup half B_tg[64 * 128];
    q35_g128_otf_impl<32, 64, 128>(X, W, S, Y, p, B_tg, tid, tg);
}

kernel void q35_g128_mpp_bm64(device half* X[[buffer(0)]], device const uint4* W[[buffer(1)]],
    device const half* S[[buffer(2)]], device half* Y[[buffer(3)]], constant Q35LinearParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup half B_tg[64 * 128];
    q35_g128_otf_impl<64, 64, 128>(X, W, S, Y, p, B_tg, tid, tg);
}

kernel void q35_g128_mpp_bm128(device half* X[[buffer(0)]], device const uint4* W[[buffer(1)]],
    device const half* S[[buffer(2)]], device half* Y[[buffer(3)]], constant Q35LinearParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup half B_tg[64 * 128];  // 16 KB
    q35_g128_otf_impl<128, 64, 128>(X, W, S, Y, p, B_tg, tid, tg);
}

// -----------------------------------------------------------------------------
// T21: W8A8 OTF-unpack prototype (per-row W int8 scale, single int32 accumulator).
// Dynamic per-row symmetric INT8 quantization of X [M,K] -> Xq [M,K] + SX [M].
// Grid: (M, 1, 1), TG: (128, 1, 1): one threadgroup per token row.
// -----------------------------------------------------------------------------
struct Q35QuantParams { uint M, K, ng, pad; };

kernel void q35_quantize_x_row_int8(
    device const half* X [[buffer(0)]],
    device int8_t* Xq [[buffer(1)]],
    device half* SX [[buffer(2)]],
    constant Q35QuantParams& qp [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= qp.M) return;
    threadgroup float sgmax[4];
    const uint K = qp.K;
    const uint k8 = K >> 3;
    device const half4* x4 = reinterpret_cast<device const half4*>(const_cast<device half*>(X + ulong(row) * K));
    half4 mx = half4(0.0h);
    for (uint i = tid; i < k8; i += 128u) {
        mx = max(mx, max(abs(x4[i * 2u]), abs(x4[i * 2u + 1u])));
    }
    float local_max = float(max(max(mx.x, mx.y), max(mx.z, mx.w)));
    local_max = simd_max(local_max);
    if (lane == 0u) sgmax[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = max(max(sgmax[0], sgmax[1]), max(sgmax[2], sgmax[3]));
    const half scale_h = half(rmax * (1.0f / 127.0f));
    if (tid == 0u) SX[row] = scale_h;
    const float inv_s = (float(scale_h) > 0.0f) ? (1.0f / float(scale_h)) : 0.0f;
    device char4* q4 = reinterpret_cast<device char4*>(Xq + ulong(row) * K);
    for (uint i = tid; i < k8; i += 128u) {
        float4 a = clamp(rint(float4(x4[i * 2u]) * inv_s), -127.0f, 127.0f);
        float4 b = clamp(rint(float4(x4[i * 2u + 1u]) * inv_s), -127.0f, 127.0f);
        q4[i * 2u]     = char4(int4(a));
        q4[i * 2u + 1u] = char4(int4(b));
    }
}

// Per-row W int8 scale: q_w = round(code * s_g / SMA[row]) * SMA[row] with SMA = max_g s_g / 127;
// single int32 accumulate across all K (mode::multiply_accumulate), output scaled by SX[m]*SMA[n].
template <int BM, int BN, int BK>
inline void q35_int8row_mpp_impl(
    device const int8_t* Xq, device const half* SX, device const float* SMA,
    device const uint4* W, device const half* S, device half* Y,
    constant Q35LinearParams& p, threadgroup int8_t* B_tg, uint tid, uint2 tgid
) {
    static_assert(BK == 256 && BN == 64, "BK=256/BN=64 unpack mapping");
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xq), dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_tg, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY  = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;

    const uint ng = p.num_g;
    const uint ntiles = ng >> 1;
    // 2 threads per N row: thread q handles K half q (one g128 group per BK=256 tile).
    const uint row = tid >> 1, q = tid & 1u;
    const uint g_row = uint(n0) + row;
    const bool valid_row = (g_row < p.N);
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

kernel void q35_int8row_mpp_bm128_bn64(device const int8_t* Xq[[buffer(0)]], device const half* SX[[buffer(1)]],
    device const float* SMA[[buffer(2)]], device const uint4* W[[buffer(3)]], device const half* S[[buffer(4)]],
    device half* Y[[buffer(5)]], constant Q35LinearParams& p[[buffer(6)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup int8_t B_tg[64 * 256];  // 16 KB array (32 KB MPP total)
    q35_int8row_mpp_impl<128, 64, 256>(Xq, SX, SMA, W, S, Y, p, B_tg, tid, tg);
}
