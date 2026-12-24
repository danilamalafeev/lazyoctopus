#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct LinearParams {
    uint M;
    uint N;
    uint K;
    uint N_padded;
    uint K_padded;
    uint num_k_blocks;
    uint w2bit_row_u32_stride;
    uint pad0;
};

// -----------------------------------------------------------------------------
// Metal 4.1 MPP Helper: exact block-160 matmul2d (BM=32, BN=64, BK=160, 4 SG)
// Handles arbitrary non-multiple-of-160 K via strided tensor view of B.
// -----------------------------------------------------------------------------
template <typename RightElem, typename RawPtr>
inline void gemm_mpp_blk160_impl(
    device half*      A,      // [M, K] row-major
    device RawPtr*    B,      // [N_padded, K_padded] row-major (packed)
    device half*      scales, // [num_k_blocks, N_padded]
    device half*      Y,      // [M, N]
    constant LinearParams& p,
    uint2             tgid
) {
    const int m0 = int(tgid.y * 32u);
    const int n0 = int(tgid.x * 64u);
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device RightElem, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>(int(p.K), int(p.N)), metal::array<int32_t, 2>{1, int(p.K_padded)});
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 160, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto mY  = tY.slice(n0, m0);

    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    auto tmp = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int full_blocks = int(p.K / 160u);
    for (int blk = 0; blk < full_blocks; ++blk) {
        auto mA = tA.slice(blk * 160, m0);
        auto mB = tB.slice(blk * 160, n0);
        op.run(mA, mB, tmp);
        device const half* sb = scales + blk * int(p.N_padded) + n0;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                acc[i] = fma(tmp[i], float(sb[idx[0]]), acc[i]);
            }
        }
    }

    if (uint(full_blocks * 160) < p.K) {
        constexpr auto desc_tail = matmul2d_descriptor(
            32, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc_tail, execution_simdgroups<4>> op_tail;
        auto mA = tA.slice(full_blocks * 160, m0);
        auto mB = tB.slice(full_blocks * 160, n0);
        op_tail.run(mA, mB, tmp);
        device const half* sb = scales + full_blocks * int(p.N_padded) + n0;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                acc[i] = fma(tmp[i], float(sb[idx[0]]), acc[i]);
            }
        }
    }

    auto out_h = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    }
    out_h.store(mY);
}

// -----------------------------------------------------------------------------
// 9. Metal 4.1 MPP int4b_format GEMM (block-160 exact, ~4.10 bpw)
// -----------------------------------------------------------------------------
kernel void gemm_int4_mpp(
    device half*           X      [[buffer(0)]],
    device uchar*          W      [[buffer(1)]],
    device half*           scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    constant LinearParams& p      [[buffer(4)]],
    uint2                  tgid   [[threadgroup_position_in_grid]]
) {
    gemm_mpp_blk160_impl<metal::int4b_format, uchar>(X, W, scales, Y, p, tgid);
}

// -----------------------------------------------------------------------------
// 10. Metal 4.1 MPP int8 GEMM (block-160 exact, ~8.10 bpw)
// -----------------------------------------------------------------------------
kernel void gemm_int8_mpp(
    device half*           X      [[buffer(0)]],
    device int8_t*         W      [[buffer(1)]],
    device half*           scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    constant LinearParams& p      [[buffer(4)]],
    uint2                  tgid   [[threadgroup_position_in_grid]]
) {
    gemm_mpp_blk160_impl<int8_t, int8_t>(X, W, scales, Y, p, tgid);
}

// -----------------------------------------------------------------------------
// 11. Metal 4.1 MPP int4b_format per-channel GEMM (BitNet b1.58 mode: 1 scale/row)
//     Zero tmp cooperative_tensor -> full Apple M5 Pro Neural Accelerator speed!
// -----------------------------------------------------------------------------
kernel void gemm_int4_mpp_perch(
    device half*           X      [[buffer(0)]],
    device uchar*          W      [[buffer(1)]],
    device half*           scales [[buffer(2)]],
    device half*           Y      [[buffer(3)]],
    constant LinearParams& p      [[buffer(4)]],
    uint2                  tgid   [[threadgroup_position_in_grid]]
) {
    const int m0 = int(tgid.y * 64u);
    const int n0 = int(tgid.x * 64u);
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>(int(p.K), int(p.N)), metal::array<int32_t, 2>{1, int(p.K_padded)});
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 160, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto mY  = tY.slice(n0, m0);

    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const int full_blocks = int(p.K / 160u);
    for (int blk = 0; blk < full_blocks; ++blk) {
        auto mA = tA.slice(blk * 160, m0);
        auto mB = tB.slice(blk * 160, n0);
        op.run(mA, mB, acc);
    }
    if (uint(full_blocks * 160) < p.K) {
        constexpr auto desc_tail = matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_tail, execution_simdgroups<4>> op_tail;
        auto mA = tA.slice(full_blocks * 160, m0);
        auto mB = tB.slice(full_blocks * 160, n0);
        op_tail.run(mA, mB, acc);
    }

    auto out_h = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), half>();
    device const half* sb = scales + n0;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(acc[i] * float(sb[idx[0]]));
        }
    }
    out_h.store(mY);
}


// -----------------------------------------------------------------------------
// 12. Dynamic symmetric per-row (per-token) INT8 activation quantization
//     half X[M, K] -> int8_t X_q[M, K] + half x_scale[M] (absmax / 127)
//     Grid: (M, 1, 1), TG: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void quantize_x_per_row_int8(
    device const half*     X       [[buffer(0)]],
    device int8_t*         X_q     [[buffer(1)]],
    device half*           x_scale [[buffer(2)]],
    constant LinearParams& p       [[buffer(3)]],
    uint                   row     [[threadgroup_position_in_grid]],
    uint                   tid     [[thread_position_in_threadgroup]],
    uint                   sg_lane [[thread_index_in_simdgroup]],
    uint                   sg_id   [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    threadgroup float sg_max[4];

    const uint K = p.K;
    device const half* x_row = X + size_t(row) * K;
    device int8_t*     q_row = X_q + size_t(row) * K;
    const bool aligned8 = ((K & 7u) == 0u);

    float local_max = 0.0f;
    if (aligned8) {
        const uint k8 = K >> 3;
        device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
        half4 mx = half4(0.0h);
        for (uint i = tid; i < k8; i += 128u) {
            mx = max(mx, max(abs(x4[i * 2u]), abs(x4[i * 2u + 1u])));
        }
        local_max = float(max(max(mx.x, mx.y), max(mx.z, mx.w)));
    } else {
        for (uint k = tid; k < K; k += 128u) {
            local_max = max(local_max, fabs(float(x_row[k])));
        }
    }

    local_max = simd_max(local_max);
    if (sg_lane == 0u) sg_max[sg_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float row_max = (sg_lane < 4u) ? sg_max[sg_lane] : 0.0f;
        row_max = simd_max(row_max);
        if (sg_lane == 0u) sg_max[0] = row_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const half  scale_h = half(sg_max[0] * (1.0f / 127.0f));
    const float inv_s   = (float(scale_h) > 0.0f) ? (1.0f / float(scale_h)) : 0.0f;
    if (tid == 0u) x_scale[row] = scale_h;

    if (aligned8) {
        const uint k8 = K >> 3;
        device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
        device char4*       q4 = reinterpret_cast<device char4*>(q_row);
        for (uint i = tid; i < k8; i += 128u) {
            float4 a = clamp(rint(float4(x4[i * 2u])      * inv_s), -127.0f, 127.0f);
            float4 b = clamp(rint(float4(x4[i * 2u + 1u]) * inv_s), -127.0f, 127.0f);
            q4[i * 2u]      = char4(int4(a));
            q4[i * 2u + 1u] = char4(int4(b));
        }
    } else {
        for (uint k = tid; k < K; k += 128u) {
            q_row[k] = int8_t(int(clamp(rint(float(x_row[k]) * inv_s), -127.0f, 127.0f)));
        }
    }
}

// -----------------------------------------------------------------------------
// Metal 4.1 MPP W8A8/W4A8 per-channel helper (int8_t x RightElem -> int32_t)
// Uses BK = dynamic_extent + multiply_accumulate for peak Neural Accelerator speed.
// -----------------------------------------------------------------------------
template <typename RightElem, typename RawPtr, int BM, int BN, int NSG>
inline void gemm_wa8_mpp_perch_impl(
    device int8_t*         X_q,     // [M, K] row-major
    device RawPtr*         W,       // [N_padded, K_padded] row-major (packed)
    device half*           w_scale, // [N_padded] (1 scale per output row)
    device half*           x_scale, // [M] (1 scale per token)
    device half*           Y,       // [M, N] row-major
    constant LinearParams& p,
    uint2                  tgid
) {
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= int(p.M) || n0 >= int(p.N)) return;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        X_q, dextents<int32_t, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device RightElem, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>(int(p.K), int(p.N)), metal::array<int32_t, 2>{1, int(p.K_padded)});
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.N), int(p.M)));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);

    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0;
    }
    op.run(mA, mB, acc);

    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    device const half* sw = w_scale + n0;
    device const half* sx = x_scale + m0;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(float(acc[i]) * float(sx[idx[1]]) * float(sw[idx[0]]));
        }
    }
    out_h.store(mY);
}

// -----------------------------------------------------------------------------
// 13. Metal 4.1 MPP W8A8 per-channel GEMM (int8 x int8 -> int32)
//     Grid: ((N + 127) / 128, (M + 63) / 64, 1), TG: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_w8a8_mpp_perch(
    device int8_t*         X_q     [[buffer(0)]],
    device int8_t*         W       [[buffer(1)]],
    device half*           w_scale [[buffer(2)]],
    device half*           x_scale [[buffer(3)]],
    device half*           Y       [[buffer(4)]],
    constant LinearParams& p       [[buffer(5)]],
    uint2                  tgid    [[threadgroup_position_in_grid]]
) {
    gemm_wa8_mpp_perch_impl<int8_t, int8_t, 64, 128, 4>(X_q, W, w_scale, x_scale, Y, p, tgid);
}

// -----------------------------------------------------------------------------
// 14. Metal 4.1 MPP W4A8 per-channel GEMM (int8 x int4b_format -> int32)
//     Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1); requires even K
// -----------------------------------------------------------------------------
kernel void gemm_w4a8_mpp_perch(
    device int8_t*         X_q     [[buffer(0)]],
    device uchar*          W       [[buffer(1)]],
    device half*           w_scale [[buffer(2)]],
    device half*           x_scale [[buffer(3)]],
    device half*           Y       [[buffer(4)]],
    constant LinearParams& p       [[buffer(5)]],
    uint2                  tgid    [[threadgroup_position_in_grid]]
) {
    gemm_wa8_mpp_perch_impl<metal::int4b_format, uchar, 64, 64, 4>(X_q, W, w_scale, x_scale, Y, p, tgid);
}
