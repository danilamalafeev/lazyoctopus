# MPP (`mpp::tensor_ops`) Cheat Sheet — extracted from local Xcode headers + repo

## Includes / namespaces

```metal
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
```

## Tensors

```metal
auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
    A_ptr, dextents<int32_t, 2>(int(K), int(M)));          // column-major logical (K rows, M cols)
auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
    B_tg, dextents<int32_t, 2>(int(BK), int(BN)));          // [K/BK, N/BN] logical
auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
    Y_ptr, dextents<int32_t, 2>(int(N), int(M)));

auto mA0 = tA.slice(0, m0);     // slice(offset_dim0, offset_dim1)
auto mY  = tY.slice(n0, m0);
```

Strided device tensor (e.g. non-contiguous padded weights, `shaders/kernels_mpp.metal`):

```metal
auto tB = tensor<device RightElem, dextents<int32_t, 2>, tensor_inline>(
    B_ptr, dextents<int32_t, 2>(int(K), int(N)),
    metal::array<int32_t, 2>{1, int(K_padded)});
```

## Descriptor + op

```metal
constexpr auto desc = matmul2d_descriptor(
    BM, BN, BK,              // local tile dims. BK can be int(dynamic_extent)
    false,                   // transpose_left
    true,                    // transpose_right (NT: A[M,K] * B[N,K]^T)
    false,                   // relaxed_precision
    matmul2d_descriptor::mode::multiply_accumulate); // or ::multiply

matmul2d<desc, execution_simdgroups<4>> op;   // dispatch tg = (threadExecutionWidth*4, 1, 1) = 128T
auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
op.run(mA, tB, acc);                           // or tmp
```

- `get_destination_cooperative_tensor<TA, TB, DstElem>()` returns a `cooperative_tensor` distributed across the
  4 SIMD groups. Auto layout by default; there is also `layout::linear` (requires `execution_simdgroups<1>`).
- Access / initialize:

```metal
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;

auto idx = acc.get_multidimensional_index(i);   // idx[0] = N coordinate, idx[1] = M coordinate
```

- Converting accumulator to half output and storing to a tensor slice:

```metal
auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
out_h.store(mY);
```

- Tiling / K-loop pattern in `q35_g128_otf_impl`:
  - `desc` uses `BK = 128`, `BN = 64`; outer grid `(ceil(N/BN), ceil(M/BM), 1)`.
  - OTF unpack group into `threadgroup half B_tg[BN * BK]` (64*128*2 = 16 KB).
  - 2 barriers per K group: after unpack, after `op.run`.
  - `acc` initialized once to zero; `mode::multiply_accumulate` accumulates across `op.run` calls.

## `int4b_format` / `uint4b_format`

- Mapped in `__impl/MPPTensorOpsUtility.h` (`__type_to_tensor_ops_datatype<metal::int4b_format>` / `uint4b_format`).
- Available only when `__HAVE_INT2B_FORMAT_TYPE__` (Metal 4.x).
- `mpp` datatype table also covers `half`, `float`, `bfloat`, int2/4/8/16/32, uint2/4/8/16/32, fp4/fp8.

## Validation / debugging

- Daemon automatically runs candidate shader changes with:
  `MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert MTL_SHADER_VALIDATION=1
   MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1`.
- `shaders/qwen35_mpp.metal` is runtime-compiled only if `MTLLanguageVersion4_0` is accepted; a silent
  compile failure disables MPP and falls back to GEMV (performance will regress, parity may still pass).
- Exact greedy token parity across `bonsai2_*` suites is mandatory before any KEEP verdict.
