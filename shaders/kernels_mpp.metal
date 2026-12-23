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
