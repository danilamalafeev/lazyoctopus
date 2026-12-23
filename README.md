# DualTernaryLinear (Apple Silicon / Metal 3.1 + Metal 4.1 MPP)

Foundational **C++20 + Metal** dual-layout ternary linear layer (`Y = X @ W^T`, `W ∈ {-1, 0, +1}`, blockwise FP16 scales with block size `160`) and cold-DRAM benchmark suite for a future modular ternary inference engine on Apple Silicon.

## Core Architecture

Stores one logical weight matrix `W` in dual physical layouts inside a single zero-allocation struct (`DualTernaryLinear`):

1. **Layout A — Decode (`M < M*`):** Ultra-dense **Base-243** (5 trits/byte, `1.60` bpw) + flat FP16 scales (SoA, block size `160` = `32` bytes = two `uint4` loads, `+0.10` bpw → **~1.70 bpw** total). Rows along `K` are padded with byte `121` (`0x79`, encoding `(0,0,0,0,0)`). Both `gemv_2bit` and `gemv_base243_lut` use `M_TILE = 1, 2, 4, 8` template specialization so register pressure scales strictly with batch size.
2. **Layout B — Prefill (`M >= M*`):**
   - **Metal 4.1 MPP (`mpp::tensor_ops::matmul2d`):** Row-major `metal::int4b_format` (**~4.10 bpw**, exact block-160 FP16 scaling via `cooperative_tensor`, `BM=32, BN=64, BK=160`) — automatically enabled on macOS 26/27+, plus `gemm_int8_mpp` (`int8_t`) and `gemm_int4_mpp_perch` (1 scale/row BitNet b1.58 mode reaching full Neural Accelerator throughput).
   - **Metal 3.1 fallback (`simdgroup_matrix<half, 8, 8>`):** Pre-swizzled `2-bit` (~2.10 bpw) and `int8` (~8.10 bpw) tiled GEMMs (`BM=64, BN=64, BK=32`, FP32 accumulation).

Also includes an external **`MPSMatrixMultiplication` (FP16)** baseline (`mps_fp16_ref`).

## Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ternary_bench
uv run --offline --python /opt/anaconda3/bin/python3 --with matplotlib python3 scripts/plot.py --csv results.csv --out-dir plots
```

## Results — Apple M5 Pro (20 GPU cores, 48 GB Unified Memory, Metal 4.1)

- **Verification:** **140 / 140 PASS** across `1005×1000`, `1024×1000`, `1024×1024`, and `4096×14336`. Both `gemm_int4_mpp` and `gemm_int8_mpp` report **`max_abs = 0.00000`** vs CPU FP32 reference.
- **Cold-DRAM Ring Timing:** Batched GPU timestamps (`GPUStartTime` / `GPUEndTime`) cycling across a `≥ 280 MB` ring of distinct weight layers to defeat SLC caching.
- **DRAM Read Ceiling (`bw_read_ceiling`, 1024 MB):** **260.88–297.54 GB/s** (260.88 GB/s during this sweep).

### Crossover `M*` Drop (Metal 3.1 → Metal 4.1 MPP)

| Shape (`N×K`) | Metal 3.1 `M*` | Metal 4.1 MPP `M*` | `M=1` `base243_lut` | `M=1` `MPS FP16` | `M=32` `gemm_int4_mpp` | `M=32` `MPS FP16` | `M=512` `gemm_int4_mpp` (blk-160) | `M=512` `int4_mpp_perch` (1 scale/row) | `M=512` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | `64` | **`16`** | **82.1 µs** | 425.3 µs | **447.3 µs (8.4 TF/s)** | 458.8 µs (8.2 TF/s) | 3.70 ms (16.2 TF/s) | **2.10 ms (28.7 TF/s)** | 1.95 ms (30.9 TF/s) |
| `14336×4096` | `32` | **`8`** | **81.0 µs** | 425.6 µs | **331.7 µs (11.3 TF/s)** | 488.5 µs (7.7 TF/s) | 3.54 ms (17.0 TF/s) | **1.94 ms (31.0 TF/s)** | 1.99 ms (30.2 TF/s) |
| `5120×17408` | `32` | **`8`** | **127.6 µs** | 668.1 µs | **516.7 µs (11.0 TF/s)** | 751.6 µs (7.6 TF/s) | 5.58 ms (16.3 TF/s) | **3.20 ms (28.5 TF/s)** | 3.10 ms (29.4 TF/s) |

### Key Takeaways

- **Why Metal 3.1 capped at ~7.6 TFLOP/s vs 31+ TFLOP/s in Metal 4.1 MPP:**
  - Isolated `1024×4096×4096` micro-probe on Apple M5 Pro:
    - Metal 3.1 `simdgroup_matrix<half,8,8> → float` (direct load, no `threadgroup`): **4.51 ms (7.63 TF/s)**
    - Metal 4.1 `mpp::tensor_ops::matmul2d` (`half × int4b_format → float`): **1.089 ms (31.56 TF/s)**
    - Metal 4.1 `mpp::tensor_ops::matmul2d` (`int8_t × int8_t → int32_t`): **0.635 ms (54.09 TOP/s)**
    - `MPSMatrixMultiplication` (FP16): **1.10 ms (31.15 TF/s)**
- **Decode (`M=1..4`):** `DualTernaryLinear` beats `MPSMatrixMultiplication` by **2×–5.3×** at **~1.70 bpw** (Base-243) / **~2.10 bpw** (2-bit).
- **Mid-batch (`M=16..32`):** Exact block-160 `gemm_int4_mpp` (`4.10 bpw`) beats **both** Metal 3.1 `gemm_2bit_tiled` (**3.3×–3.6× faster**) and **`MPS FP16`** (up to **1.47× faster** at `M=32`) with **4× less memory than FP16**.
- **Prefill (`M=64..512`, BitNet b1.58 per-channel mode):** `gemm_int4_mpp_perch` hits **26.2–31.0 TFLOP/s** — **1.94× faster than `MPS FP16` at `M=64`** (`435 µs` vs `845 µs` on `5120×17408`) and **matches/beats `MPS FP16` at `M=128..512`** with **4× less memory**.
- **Exact block-160 overhead:** The gap between `gemm_int4_mpp` (`~16.2–17.1 TF/s`) and `gemm_int4_mpp_perch` (`~28.5–31.0 TF/s`) comes solely from maintaining a second `cooperative_tensor<float>` (`tmp`) to apply per-160 block scales inside the `K` loop.
- **Plots:** [dual_ternary_sweep.png](plots/dual_ternary_sweep.png) and [decode_speedup_vs_2bit.png](plots/decode_speedup_vs_2bit.png).
