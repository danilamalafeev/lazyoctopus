---
name: metal4-mpp
description: Use when writing or optimizing Metal 4.1 MetalPerformancePrimitives (MPP) tensor_ops kernels on Apple Silicon (matmul2d, cooperative_tensor, int4b_format, OTF 2bit_g128 unpack).
---

# Metal 4.1 MPP (MetalPerformancePrimitives / `metal_tensor`) on this Mac

## Discovered Xcode SDK headers (verified on this machine)

```bash
SDK="$(xcrun --show-sdk-path)"   # /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
MPP="$SDK/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers"
ls "$MPP"
# MetalPerformancePrimitives.h
# MPPTensorOpsMatMul2d.h
# MPPTensorOpsConvolution2d.h
# __impl/MPPTensorOpsMatMul2dImpl.h
# __impl/MPPTensorOpsUtility.h
# __impl/MPPTensorOpsTypes.h
# __impl/MPPTensorOpsTraits.h
# __impl/MPPTensorOpsAvailability.h
```

Useful grep commands:

```bash
grep -n "matmul2d_descriptor\|get_destination_cooperative_tensor\|get_capacity\|is_valid_element\|multidimensional_index" "$MPP/MPPTensorOpsMatMul2d.h"
grep -rn "int4b_format\|uint4b_format" "$MPP/__impl/"
grep -rn "cooperative_tensor" "$MPP/__impl/MPPTensorOpsMatMul2dImpl.h" | head
```

Key facts discovered from the local headers:
- `metal::int4b_format` / `metal::uint4b_format` map to tensor-ops datatypes in
  `$MPP/__impl/MPPTensorOpsUtility.h` lines ~80-88.
- `matmul2d_descriptor(m, n, k, transpose_left, transpose_right, relaxed_precision, mode)` is defined in
  `$MPP/MPPTensorOpsMatMul2d.h` (~lines 493-530). `mode` is `multiply` or `multiply_accumulate`.
  `k = dynamic_extent` lets the op read K from the input tensor extents.
- `cooperative_tensor` is the compiler/tensor API returned by
  `matmul2d::get_destination_cooperative_tensor<TA, TB, float>()` (see `MPPTensorOpsMatMul2d.h` ~lines 285, 705).
  Commonly used methods: `get_capacity()`, `is_valid_element(i)`, `operator[]`, `get_multidimensional_index(i)`, `store(tensor)`.
- Hardware ceilings measured on M5 Pro: FP16/INT4 MPP ~`31.6 TF/s`, per-channel W4A8/W8A8 up to `53-60 TOP/s`,
  Metal 3.1 `simdgroup_matrix` caps at `7.63 TF/s`.

## Local toolchain caveat (important)

- The offline `metal` compiler toolchain component is **not installed** on this Mac:
  `xcrun -sdk macosx metal --version` fails with `missing Metal Toolchain`.
- `CMakeLists.txt` probes this and falls back to runtime compilation from shader source.
  `src/bonsai2_main.mm` compiles `shaders/qwen35_ops.metal` with `MTLLanguageVersion3_1` and
  `shaders/qwen35_mpp.metal` with `MTLLanguageVersion4_0` via `MTLDevice newLibraryWithSource:`. If the
  MPP shader fails to compile at runtime it is silently disabled (`q2_mpp32/q2_mpp64 = nil`, falls back to M=1..4 GEMV).
- Always validate shader edits through `bench_submit.py` / `bench_manager` (the daemon automatically runs a
  `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ...` pass whenever a `.metal` file changed).

## Repo references (patterns that work here)

- `shaders/qwen35_mpp.metal`: OTF `2bit_g128 -> threadgroup half B_tg[64*128]` (16 KB) then
  `matmul2d<desc, execution_simdgroups<4>>` with `matmul2d_descriptor(BM, 64, 128, false, true, false,
  mode::multiply_accumulate)`; loop over K/128 groups with 2 threadgroup barriers per group.
  `BM=32` (`q35_g128_mpp_bm32`) used for `8 <= M <= 48`, `BM=64` for `M > 48`.
- `shaders/kernels_mpp.metal`: `gemm_mpp_blk160_impl` uses block-160 `matmul2d`, two
  `cooperative_tensor<float>` (accum + tmp) for per-block scales, plus a `dynamic_extent` tail descriptor.
- `shaders/block_ops.metal` lines 2422-2530: 8-split Flash-Decoding reference for `hd=128` (not MPP).

## Rules of thumb

- Keep threadgroup memory `<= 32 KB` total. Current `B_tg[64*128]` half = 16 KB; double-buffering fits in 32 KB only
  if the tile is `BN=64, BK=64` (8 KB) or you budget carefully.
- `execution_simdgroups<4>` expects `threadsPerThreadgroup = (threadExecutionWidth*4,1,1)` = 128 threads on Mac.
- Do not duplicate `Layout B` weights; OTF unpack from the single `2bit_g128` layout is mandatory.
- Parity is checked on greedy token output via `bench_submit.py`; kernel timing is only trusted after exact parity.

See `references/mpp_idioms.md` for the compact API cheat sheet and `references/apple_mpp_guide.txt` (best-effort
text extraction of Apple's MPP Programming Guide PDF, if available).
