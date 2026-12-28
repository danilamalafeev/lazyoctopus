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

// -----------------------------------------------------------------------------
// H1b: GDN in_proj_a/in_proj_b dense FP16 matmul via MPP tensor ops.
// Wpad [128, K] = in_a rows 0..nv-1, in_b rows nv..2nv-1, zero-padded to 128.
// Y_a [M, nv], Y_b [M, nv]; N tiles BN=64 (2 tiles), BM=64, BK=128.
// Grid = (2, ceil(M/BM), 1), tg = (128, 1, 1).
// -----------------------------------------------------------------------------
struct Q35DenseAbParams { uint M, N, K, pad; };

kernel void q35_f16_dense_ab_mpp(
    device const half* X    [[buffer(0)]], // [M, K]
    device const half* Wpad [[buffer(1)]], // [128, K]
    device half*       Ya   [[buffer(2)]], // [M, N]
    device half*       Yb   [[buffer(3)]], // [M, N]
    constant Q35DenseAbParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 32, BN = 64, BK = 128;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= 128) return;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(Wpad), dextents<int32_t, 2>(int(p.K), 128));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    const uint K = p.K;
    for (uint k = 0u; k < K; k += uint(BK)) {
        auto mA = tA.slice(int(k), m0);
        auto mB = tB.slice(int(k), n0);
        op.run(mA, mB, acc);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(n0) + uint(idx[0]);
            const uint m = uint(m0) + uint(idx[1]);
            if (m < p.M) {
                if (n < p.N) Ya[ulong(m) * p.N + n] = half(acc[i]);
                else if (n < 2u * p.N) Yb[ulong(m) * p.N + (n - p.N)] = half(acc[i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// H3a: MPP FP16 tiled causal FlashAttention prefill (hd=256, rotary_dim=64).
// BQ=32 queries per TG, BK=64 keys per tile, 4 SIMD groups / 128 threads.
// QK^T: Qrot [32,256] (device strided) x K_cache^T [256,64] (device strided) -> fp32 scores.
// FP32 online softmax with causal mask (t <= pos+m, t < t_limit), P rounded to half in TG.
// PV: P [32,64] (threadgroup) x V_cache [64,256] (device strided) -> persistent fp32 O acc,
// rescaled by per-row alpha each tile. Epilogue: O/l * sigmoid(gate) -> half.
// W2 H7: BQ=16 / BK=128, 8 lanes/query row, contiguous 16-col lanes (vectorized
// float4 score loads + half4 P stores). TG arrays 8704+4352 B = 13.0 KB (26 KB doubled).
// Grid = (ceil(M/16), nh, 1), tg = (128,1,1).
// -----------------------------------------------------------------------------
struct Q35AttnMppParams { uint M, nh, nkv, hd, rotary_dim, pos, max_seq, pad; float eps, theta, scale, pad2; };

#define Q35_MPPA_BQ 16
#define Q35_MPPA_BK 128
#define Q35_MPPA_STRIDE 136  // row stride for score (float) and P (half) TG staging

kernel void qwen35_attn_prefill_mpp(
    device const half*     QKV     [[buffer(0)]], // gate source [M, nh*512 + 2*nkv*256]
    device const half*     K_cache [[buffer(1)]], // [max_seq+64, nkv*256]
    device const half*     V_cache [[buffer(2)]], // [max_seq+64, nkv*256] (zero padded)
    device half*           O       [[buffer(3)]], // [M, nh*256]
    device const half*     Qrot    [[buffer(4)]], // [M+32, nh, 256]
    constant Q35AttnMppParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BQ = Q35_MPPA_BQ;
    constexpr int BK = Q35_MPPA_BK;
    const uint h = tgid.y;
    const uint m0 = tgid.x * uint(BQ);
    if (h >= p.nh || m0 >= p.M || p.hd != 256u) return;
    const uint q_tot = p.nh * 512u, kv_dim = p.nkv * 256u, qkv_stride = q_tot + 2u * kv_dim;
    const uint kv_group = p.nh / p.nkv, kv_h = h / kv_group;
    const float scale_log2e = p.scale * 1.4426950408889634f;
    const uint jn = min(uint(BQ), p.M - m0);
    const uint t_limit = min(p.pos + m0 + jn, p.max_seq);

    threadgroup float s_tg[BQ * Q35_MPPA_STRIDE]; // 8.7 KB
    threadgroup half  p_tg[BQ * Q35_MPPA_STRIDE]; // 4.3 KB (stride padded for bank spread)
    threadgroup float alpha_tg[BQ];
    threadgroup float invl_tg[BQ];

    constexpr auto desc_qk = matmul2d_descriptor(BQ, BK, 256, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(BQ, 256, BK, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(Qrot) + ulong(m0) * ulong(p.nh) * 256u + ulong(h) * 256u,
        dextents<int32_t, 2>(256, BQ),
        metal::array<int32_t, 2>{1, int(p.nh * 256u)});
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        p_tg, dextents<int32_t, 2>(BK, BQ), metal::array<int32_t, 2>{1, int(Q35_MPPA_STRIDE)});

    device half* kbase = const_cast<device half*>(K_cache) + ulong(kv_h) * 256u;
    device half* vbase = const_cast<device half*>(V_cache) + ulong(kv_h) * 256u;
    auto tK0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        kbase, dextents<int32_t, 2>(256, BK), metal::array<int32_t, 2>{1, int(kv_dim)});
    auto tV0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        vbase, dextents<int32_t, 2>(256, BK), metal::array<int32_t, 2>{1, int(kv_dim)});

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i)
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0f;

    const uint row = tid >> 3;  // 0..15 softmax row owned by this group of 8 lanes
    const uint sub = tid & 7u;  // 0..7 lane within row group
    const uint col0 = sub * 16u;
    const bool row_valid = (row < jn);
    const uint qpos = p.pos + m0 + row;
    float m_run = -INFINITY, l_run = 0.0f;

    const uint n_tiles = (t_limit + uint(BK) - 1u) / uint(BK);
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        const uint tb = ti * uint(BK);
        auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            kbase + ulong(tb) * kv_dim, dextents<int32_t, 2>(256, BK),
            metal::array<int32_t, 2>{1, int(kv_dim)});
        op_qk.run(tQ, tK, s_acc);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) {
                auto idx = s_acc.get_multidimensional_index(i);
                s_tg[uint(idx[1]) * uint(Q35_MPPA_STRIDE) + uint(idx[0])] = s_acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[16];
        float lmax = -INFINITY;
        const uint sbase = row * uint(Q35_MPPA_STRIDE) + col0;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 v4 = *reinterpret_cast<threadgroup const float4*>(&s_tg[sbase + 4u * k]);
            const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                const uint j = 4u * k + q;
                const uint t = tb + col0 + j;
                const bool valid = row_valid && (t < t_limit) && (t <= qpos);
                const float v = vv[q] * scale_log2e;
                sc[j] = valid ? v : -INFINITY;
                lmax = max(lmax, sc[j]);
            }
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1u));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2u));
        lmax = max(lmax, simd_shuffle_xor(lmax, 4u));
        const float new_m = max(m_run, lmax);
        const bool any_valid = (new_m > -INFINITY);
        const float alpha = (any_valid && m_run > -INFINITY) ? exp2(m_run - new_m) : 0.0f;
        float lsum = 0.0f;
        half hv[16];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float pj = (any_valid && sc[j] > -INFINITY) ? exp2(sc[j] - new_m) : 0.0f;
            lsum += pj;
            hv[j] = half(pj);
        }
        lsum += simd_shuffle_xor(lsum, 1u);
        lsum += simd_shuffle_xor(lsum, 2u);
        lsum += simd_shuffle_xor(lsum, 4u);
        l_run = l_run * alpha + lsum;
        m_run = new_m;
        if (sub == 0u) alpha_tg[row] = alpha;
        {
            threadgroup half4* pd = reinterpret_cast<threadgroup half4*>(&p_tg[sbase]);
            pd[0] = half4(hv[0], hv[1], hv[2], hv[3]);
            pd[1] = half4(hv[4], hv[5], hv[6], hv[7]);
            pd[2] = half4(hv[8], hv[9], hv[10], hv[11]);
            pd[3] = half4(hv[12], hv[13], hv[14], hv[15]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) {
                auto idx = o_acc.get_multidimensional_index(i);
                o_acc[i] *= alpha_tg[uint(idx[1])];
            }
        }
        auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            vbase + ulong(tb) * kv_dim, dextents<int32_t, 2>(256, BK),
            metal::array<int32_t, 2>{1, int(kv_dim)});
        op_pv.run(tP, tV, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub == 0u) invl_tg[row] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto idx = o_acc.get_multidimensional_index(i);
            const uint d = uint(idx[0]);
            const uint r = uint(idx[1]);
            if (r < jn) {
                const float inv = invl_tg[r];
                device const half* gs = QKV + ulong(m0 + r) * qkv_stride + ulong(h) * 512u + 256u;
                const float g = float(gs[d]);
                O[ulong(m0 + r) * (p.nh * 256u) + ulong(h) * 256u + d] = half((o_acc[i] * inv) / (1.0f + exp(-g)));
            }
        }
    }
}

// H1 (w1_prefill_otf): BM=64/BN=128/BK=64 double-buffered OTF W8A8 tile.
// Two 8 KB threadgroup int8 buffers (16 KB array = 32 KB MPP budget): 1 barrier per
// BK=64 tile, and the next tile's unpack overlaps the previous MMA. 128 threads = 1
// per N row; each thread unpacks a full g128 group (2 uint4 W loads -> 8 uint4 TG
// stores, 16 weights each). SWAR unpack: code c in {0,1,2} (ternary weights, code 3
// never present), f = round(s_g/SMA); a = c*f (byte lanes {0,f,2f} <= 254, no cross-
// byte carry); (a + (0x80-f)) ^ 0x80 = two's-complement (c-1)*f. Produces the exact
// same int8 B_tg bytes as the reference unpack. Epilogue keeps the f32((acc*SX))*SMA
// order under mathMode fast via volatile split (bit-identical to q35_int8row_mpp_impl).
// -----------------------------------------------------------------------------
inline uint q35_unpack4_fast(uint u, uint j2, uint f, uint kw) {
    return ((((u >> j2) & 0x03030303u) * f) + kw) ^ 0x80808080u;
}

inline half q35_scale_out_half(int32_t accv, float sx, float sma) {
    float p = float(accv) * sx;
    volatile float vp = p;
    return half(float(vp) * sma);
}

inline void q35_int8row_mpp_bm64_bn128_impl(
    device const int8_t* Xq, device const half* SX, device const float* SMA,
    device const uint4* W, device const half* S, device half* Y,
    constant Q35LinearParams& p, threadgroup uint4* B_tg4, uint tid, uint2 tgid
) {
    constexpr int BM = 64, BN = 128, BK = 64;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    threadgroup int8_t* B0 = reinterpret_cast<threadgroup int8_t*>(B_tg4);
    threadgroup int8_t* B1 = B0 + 128 * 64;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xq), dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        B0, dextents<int32_t, 2>(BK, BN));
    auto tB1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        B1, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY  = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;

    const uint ng = p.num_g;
    const uint row = tid;                       // one thread per N row
    const uint g_row = uint(n0) + row;
    const bool valid_row = (g_row < p.N);
    const float sma_row = valid_row ? fmax(float(SMA[g_row]), 1e-30f) : 1.0f;
    const float inv_sma = 1.0f / sma_row;
    threadgroup uint4* dst0 = B_tg4 + row * 4u;
    threadgroup uint4* dst1 = B_tg4 + 512u + row * 4u;
    for (uint g = 0u; g < ng; ++g) {
        uint fu = 0u, kw = 0u;
        uint4 r0 = uint4(0u), r1 = uint4(0u);
        if (valid_row) {
            const int f = int(clamp(rint(float(S[ulong(g_row) * ng + g]) * inv_sma), 0.0f, 127.0f));
            fu = uint(f);
            kw = 0x80808080u - fu * 0x01010101u;
            const ulong gg = (ulong(g_row) * ng + g) * 2u;
            r0 = W[gg];
            r1 = W[gg + 1u];
        }
        {
            const uint src[4] = {r0.x, r0.y, r0.z, r0.w};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = src[w];
                dst0[w] = valid_row ? uint4(q35_unpack4_fast(u, 0u, fu, kw), q35_unpack4_fast(u, 2u, fu, kw),
                                            q35_unpack4_fast(u, 4u, fu, kw), q35_unpack4_fast(u, 6u, fu, kw))
                                    : uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0s = tA.slice(int(g * 128u), m0);
        op.run(mA0s, tB0, acc);
        {
            const uint src[4] = {r1.x, r1.y, r1.z, r1.w};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = src[w];
                dst1[w] = valid_row ? uint4(q35_unpack4_fast(u, 0u, fu, kw), q35_unpack4_fast(u, 2u, fu, kw),
                                            q35_unpack4_fast(u, 4u, fu, kw), q35_unpack4_fast(u, 6u, fu, kw))
                                    : uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA1s = tA.slice(int(g * 128u + 64u), m0);
        op.run(mA1s, tB1, acc);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint gn = min(uint(n0) + uint(idx[0]), p.N - 1u);
            const uint gm = min(uint(m0) + uint(idx[1]), p.M - 1u);
            out_h[i] = q35_scale_out_half(acc[i], float(SX[gm]), float(SMA[gn]));
        }
    }
    out_h.store(mY);
}

kernel void q35_int8row_mpp_bm64_bn128(device const int8_t* Xq[[buffer(0)]], device const half* SX[[buffer(1)]],
    device const float* SMA[[buffer(2)]], device const uint4* W[[buffer(3)]], device const half* S[[buffer(4)]],
    device half* Y[[buffer(5)]], constant Q35LinearParams& p[[buffer(6)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup uint4 B_tg4[(128 * 128) / 16];  // 16 KB array (two 8 KB buffers; 32 KB MPP total)
    q35_int8row_mpp_bm64_bn128_impl(Xq, SX, SMA, W, S, Y, p, B_tg4, tid, tg);
}


// -----------------------------------------------------------------------------
// Base-243 (BQ350002) OTF W8A8 tile: same BM=64/BN=128/BK=64 double-buffered
// layout and MMA/epilogue as q35_int8row_mpp_bm64_bn128_impl. Each thread
// unpacks one N row's g128 group from 24B A (6 uint32) + 2B B (codes 0..2 in
// base-243, 5 codes/byte) via a 256-entry device/L1 ulong LUT and the identical
// SWAR int8 formula -> bit-identical B_tg bytes, MMA order and epilogue.
// -----------------------------------------------------------------------------
template <uint J>
inline uint b243_mpp_byte(uint a0, uint a1, uint a2, uint a3, uint a4, uint a5, uint tail) {
    if constexpr (J < 24u) {
        constexpr uint Wi = J >> 2;
        constexpr uint Bi = J & 3u;
        uint w;
        if constexpr (Wi == 0u) w = a0;
        else if constexpr (Wi == 1u) w = a1;
        else if constexpr (Wi == 2u) w = a2;
        else if constexpr (Wi == 3u) w = a3;
        else if constexpr (Wi == 4u) w = a4;
        else w = a5;
        return (w >> (8u * Bi)) & 0xffu;
    } else if constexpr (J == 24u) {
        return tail & 0xffu;
    } else {
        return (tail >> 8) & 0xffu;
    }
}

// LUT entry layout (uint2, 8 bytes): .x = codes[0..3] bytes, .y = codes[1..4] bytes.
// 32-bit-only join: 4-code word starting at digit D0 of a 5-code byte stream.
template <uint D0>
inline uint b243_mpp_join(uint2 L0, uint2 L1) {
    if constexpr (D0 == 0u) return L0.x;
    else if constexpr (D0 == 1u) return L0.y;
    else if constexpr (D0 == 2u) return (L0.y >> 8) | (L1.x << 24);
    else if constexpr (D0 == 3u) return (L0.y >> 16) | (L1.x << 16);
    else return (L0.y >> 24) | (L1.x << 8);
}

inline uint b243_mpp_scale(uint cw, uint fu, uint kw) {
    return ((cw * fu) + kw) ^ 0x80808080u;
}

struct B243U5 { uint a, b, c, d, e; };

// 4 base-243 bytes (20 codes = 5 code words) -> 5 scaled int8-packed uint words.
inline B243U5 b243_mpp_block4(uint2 L0, uint2 L1, uint2 L2, uint2 L3, uint fu, uint kw) {
    B243U5 r;
    r.a = b243_mpp_scale(L0.x, fu, kw);
    r.b = b243_mpp_scale((L0.y >> 24) | (L1.x << 8), fu, kw);
    r.c = b243_mpp_scale((L1.y >> 16) | (L2.x << 16), fu, kw);
    r.d = b243_mpp_scale((L2.y >> 8) | (L3.x << 24), fu, kw);
    r.e = b243_mpp_scale(L3.y, fu, kw);
    return r;
}

inline void q35_b243_int8row_mpp_impl(
    device const int8_t* Xq, device const half* SX, device const float* SMA,
    device const uint* WA, device const ushort* WB, device const half* S,
    device half* Y, constant Q35LinearParams& p, device const uint2* lut,
    threadgroup uint4* B_tg4, uint tid, uint2 tgid
) {
    constexpr int BM = 64, BN = 128, BK = 64;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;
    threadgroup int8_t* B0 = reinterpret_cast<threadgroup int8_t*>(B_tg4);
    threadgroup int8_t* B1 = B0 + 128 * 64;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xq), dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        B0, dextents<int32_t, 2>(BK, BN));
    auto tB1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        B1, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY  = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;

    const uint ng = p.num_g;
    const uint row = tid;
    const uint g_row = uint(n0) + row;
    const bool valid_row = (g_row < p.N);
    const float sma_row = valid_row ? fmax(float(SMA[g_row]), 1e-30f) : 1.0f;
    const float inv_sma = 1.0f / sma_row;
    threadgroup uint4* d0v = B_tg4 + row * 4u;
    threadgroup uint4* d1v = B_tg4 + 512u + row * 4u;
    const device uint* waRow = WA + ulong(g_row) * (ng * 6u);
    const device ushort* wbRow = WB + ulong(g_row) * ng;
    const device half* sRow = S + ulong(g_row) * ng;
    for (uint g = 0u; g < ng; ++g) {
        uint fu = 0u, kw = 0u;
        uint q1_y = 0u, l30_y = 0u;
        const device uint2* wq = reinterpret_cast<const device uint2*>(waRow + g * 6u);
        if (valid_row) {
            const int f = int(clamp(rint(float(sRow[g]) * inv_sma), 0.0f, 127.0f));
            fu = uint(f);
            kw = 0x80808080u - fu * 0x01010101u;
            // Phase 1 (13 LUT loads, 16 scale ops): unpack exact 64 codes -> d0v[0..3].
            // Carry only q1.y and L30.y (2 uints) across op.run(tB0) for Phase 2.
            const uint2 q0 = wq[0], q1 = wq[1];
            q1_y = q1.y;
            const uchar4 ba0 = as_type<uchar4>(q0.x), ba1 = as_type<uchar4>(q0.y);
            const uchar4 ba2 = as_type<uchar4>(q1.x);
            B243U5 u = b243_mpp_block4(lut[ba0.x], lut[ba0.y], lut[ba0.z], lut[ba0.w], fu, kw);
            d0v[0] = uint4(u.a, u.b, u.c, u.d);
            uint c0 = u.e;
            u = b243_mpp_block4(lut[ba1.x], lut[ba1.y], lut[ba1.z], lut[ba1.w], fu, kw);
            d0v[1] = uint4(c0, u.a, u.b, u.c);
            c0 = u.d; uint c1 = u.e;
            u = b243_mpp_block4(lut[ba2.x], lut[ba2.y], lut[ba2.z], lut[ba2.w], fu, kw);
            d0v[2] = uint4(c0, c1, u.a, u.b);
            const uint2 L30 = lut[q1_y & 0xffu];
            l30_y = L30.y;
            d0v[3] = uint4(u.c, u.d, u.e, b243_mpp_scale(L30.x, fu, kw));
        } else {
            d0v[0] = uint4(0u); d0v[1] = uint4(0u); d0v[2] = uint4(0u); d0v[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0s = tA.slice(int(g * 128u), m0);
        op.run(mA0s, tB0, acc);
        if (valid_row) {
            // Phase 2 (13 LUT loads, 16 scale ops): unpack remaining 64 codes -> d1v[0..3]
            // while other SIMD groups finish op.run(tB0). Barrier 1 already fenced prev B1.
            const uchar4 ba3 = as_type<uchar4>(q1_y);
            const uint2 L31 = lut[ba3.y], L32 = lut[ba3.z], L33 = lut[ba3.w];
            d1v[0] = uint4(
                b243_mpp_scale((l30_y >> 24) | (L31.x << 8), fu, kw),
                b243_mpp_scale((L31.y >> 16) | (L32.x << 16), fu, kw),
                b243_mpp_scale((L32.y >> 8) | (L33.x << 24), fu, kw),
                b243_mpp_scale(L33.y, fu, kw));
            const uint2 q2 = wq[2];
            const uint tail = uint(wbRow[g]);
            const uchar4 ba4 = as_type<uchar4>(q2.x), ba5 = as_type<uchar4>(q2.y);
            B243U5 u = b243_mpp_block4(lut[ba4.x], lut[ba4.y], lut[ba4.z], lut[ba4.w], fu, kw);
            d1v[1] = uint4(u.a, u.b, u.c, u.d);
            uint c0 = u.e;
            u = b243_mpp_block4(lut[ba5.x], lut[ba5.y], lut[ba5.z], lut[ba5.w], fu, kw);
            d1v[2] = uint4(c0, u.a, u.b, u.c);
            const uint2 Lt0 = lut[tail & 0xffu];
            const uint2 Lt1 = lut[(tail >> 8) & 0xffu];
            const uint w30 = b243_mpp_scale(Lt0.x, fu, kw);
            const uint w31 = b243_mpp_scale((Lt0.y >> 24) | (Lt1.x << 8), fu, kw);
            d1v[3] = uint4(u.d, u.e, w30, w31);
        } else {
            d1v[0] = uint4(0u); d1v[1] = uint4(0u); d1v[2] = uint4(0u); d1v[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA1s = tA.slice(int(g * 128u + 64u), m0);
        op.run(mA1s, tB1, acc);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint gn = min(uint(n0) + uint(idx[0]), p.N - 1u);
            const uint gm = min(uint(m0) + uint(idx[1]), p.M - 1u);
            out_h[i] = q35_scale_out_half(acc[i], float(SX[gm]), float(SMA[gn]));
        }
    }
    out_h.store(mY);
}

kernel void q35_b243_int8row_mpp_bm64_bn128(device const int8_t* Xq[[buffer(0)]], device const half* SX[[buffer(1)]],
    device const float* SMA[[buffer(2)]], device const uint* WA[[buffer(3)]], device const ushort* WB[[buffer(4)]],
    device const half* S[[buffer(5)]], device half* Y[[buffer(6)]], constant Q35LinearParams& p[[buffer(7)]],
    device const uint2* lut[[buffer(8)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tg[[threadgroup_position_in_grid]]) {
    threadgroup uint4 B_tg4[(128 * 128) / 16];  // 16 KB array (two 8 KB buffers; 32 KB MPP total)
    q35_b243_int8row_mpp_impl(Xq, SX, SMA, WA, WB, S, Y, p, lut, B_tg4, tid, tg);
}

// -----------------------------------------------------------------------------
// H1d (w5_prefill_l2scratch): per-N-slab device int8 scratch unpack + pure
// device-tensor W8A8 MPP GEMM.
// Unpack a slab of nslab N-rows x K weights OTF into a reusable cache-hot
// int8 device scratch buffer [nslab, K] (one buffer reused across slabs), then
// run zero-branch device-tensor matmul2d over all M tiles reading scratch. The
// unpacked int8 bytes are bit-identical to the OTF threadgroup tile, the int32
// MMA accumulation is exact and order-independent, and the epilogue keeps the
// same f32((acc*SX))*SMA volatile-split order -> exact output parity.
// -----------------------------------------------------------------------------
struct Q35SlabParams { int M, N, K, ng, nslab, nbase; };

kernel void q35_unpack1_slab(device const uint4* W[[buffer(0)]], device const half* S[[buffer(1)]],
    device const float* SMA[[buffer(2)]], device uint4* out[[buffer(3)]], constant Q35SlabParams& p[[buffer(4)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tgid[[threadgroup_position_in_grid]]) {
    const uint ng = uint(p.ng);
    const uint ng8 = ng * 8u;
    const uint jobs = uint(p.nslab) * ng8;
    const uint job = tgid.x * 256u + tid;
    if (job >= jobs) return;
    const uint row = job / ng8;
    const uint rem = job - row * ng8;
    const uint g = rem >> 3;
    const uint g_row = uint(p.nbase) + row;
    const float sma_row = fmax(float(SMA[g_row]), 1e-30f);
    const float inv_sma = 1.0f / sma_row;
    const int f = int(clamp(rint(float(S[ulong(g_row) * ng + g]) * inv_sma), 0.0f, 127.0f));
    const uint fu = uint(f);
    const uint kw = 0x80808080u - fu * 0x01010101u;
    const device uint* W32 = reinterpret_cast<const device uint*>(W);
    const uint u = W32[ulong(g_row) * ng8 + rem];
    out[job] = uint4(q35_unpack4_fast(u, 0u, fu, kw), q35_unpack4_fast(u, 2u, fu, kw),
                     q35_unpack4_fast(u, 4u, fu, kw), q35_unpack4_fast(u, 6u, fu, kw));
}

kernel void q35_unpack2_slab(device const uint* WA[[buffer(0)]], device const ushort* WB[[buffer(1)]],
    device const half* S[[buffer(2)]], device const uint2* lut[[buffer(3)]], device const float* SMA[[buffer(4)]],
    device uint4* out[[buffer(5)]], constant Q35SlabParams& p[[buffer(6)]],
    uint tid[[thread_index_in_threadgroup]], uint2 tgid[[threadgroup_position_in_grid]]) {
    const uint jobs = uint(p.nslab) * uint(p.ng);
    const uint job = tgid.x * 256u + tid;
    if (job >= jobs) return;
    const uint ng = uint(p.ng);
    const uint row = job / ng;
    const uint g = job - row * ng;
    const uint g_row = uint(p.nbase) + row;
    const float sma_row = fmax(float(SMA[g_row]), 1e-30f);
    const float inv_sma = 1.0f / sma_row;
    const int f = int(clamp(rint(float(S[ulong(g_row) * ng + g]) * inv_sma), 0.0f, 127.0f));
    const uint fu = uint(f);
    const uint kw = 0x80808080u - fu * 0x01010101u;
    const device uint* waRow = WA + ulong(g_row) * (ng * 6u);
    const device ushort* wbRow = WB + ulong(g_row) * ng;
    const device uint2* wq = reinterpret_cast<const device uint2*>(waRow + g * 6u);
    const uint2 q0 = wq[0], q1 = wq[1], q2 = wq[2];
    const uint tail = uint(wbRow[g]);
    const uchar4 ba0 = as_type<uchar4>(q0.x), ba1 = as_type<uchar4>(q0.y);
    const uchar4 ba2 = as_type<uchar4>(q1.x), ba3 = as_type<uchar4>(q1.y);
    const uchar4 ba4 = as_type<uchar4>(q2.x), ba5 = as_type<uchar4>(q2.y);
    const ulong k16 = ulong(p.K) >> 4;
    device uint4* dst = out + ulong(row) * k16 + ulong(g) * 8ul;
    B243U5 u = b243_mpp_block4(lut[ba0.x], lut[ba0.y], lut[ba0.z], lut[ba0.w], fu, kw);
    dst[0] = uint4(u.a, u.b, u.c, u.d);
    uint c0 = u.e;
    u = b243_mpp_block4(lut[ba1.x], lut[ba1.y], lut[ba1.z], lut[ba1.w], fu, kw);
    dst[1] = uint4(c0, u.a, u.b, u.c);
    c0 = u.d; uint c1 = u.e;
    u = b243_mpp_block4(lut[ba2.x], lut[ba2.y], lut[ba2.z], lut[ba2.w], fu, kw);
    dst[2] = uint4(c0, c1, u.a, u.b);
    c0 = u.c; c1 = u.d; uint c2 = u.e;
    u = b243_mpp_block4(lut[ba3.x], lut[ba3.y], lut[ba3.z], lut[ba3.w], fu, kw);
    dst[3] = uint4(c0, c1, c2, u.a);
    dst[4] = uint4(u.b, u.c, u.d, u.e);
    u = b243_mpp_block4(lut[ba4.x], lut[ba4.y], lut[ba4.z], lut[ba4.w], fu, kw);
    dst[5] = uint4(u.a, u.b, u.c, u.d);
    c0 = u.e;
    u = b243_mpp_block4(lut[ba5.x], lut[ba5.y], lut[ba5.z], lut[ba5.w], fu, kw);
    dst[6] = uint4(c0, u.a, u.b, u.c);
    const uint2 Lt0 = lut[tail & 0xffu];
    const uint2 Lt1 = lut[(tail >> 8) & 0xffu];
    const uint w30 = b243_mpp_scale(Lt0.x, fu, kw);
    const uint w31 = b243_mpp_scale((Lt0.y >> 24) | (Lt1.x << 8), fu, kw);
    dst[7] = uint4(u.d, u.e, w30, w31);
}

kernel void q35_int8_slab_gemm_bm64_bn128(device const int8_t* Xq[[buffer(0)]], device const half* SX[[buffer(1)]],
    device const float* SMA[[buffer(2)]], device const int8_t* B[[buffer(3)]],
    device half* Y[[buffer(4)]], constant Q35SlabParams& p[[buffer(5)]], uint2 tgid[[threadgroup_position_in_grid]]) {
    constexpr int BM = 64, BN = 128;
    const int m0 = int(tgid.y * uint(BM));
    const int n0l = int(tgid.x * uint(BN));
    if (m0 >= p.M || n0l >= p.nslab) return;
    const int n0g = p.nbase + n0l;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xq), dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(B), dextents<int32_t, 2>(p.K, p.nslab),
        metal::array<int32_t, 2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0l);
    auto mY = tY.slice(n0g, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    op.run(mA, mB, acc);
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint gn = min(uint(n0g) + uint(idx[0]), uint(p.N) - 1u);
            const uint gm = min(uint(m0) + uint(idx[1]), uint(p.M) - 1u);
            out_h[i] = q35_scale_out_half(acc[i], float(SX[gm]), float(SMA[gn]));
        }
    }
    out_h.store(mY);
}
