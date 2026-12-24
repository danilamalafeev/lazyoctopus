# DualTernaryLinear (Apple Silicon / Metal 3.1 + Metal 4.1 MPP)

Foundational **C++20 + Metal** dual-layout ternary linear layer (`Y = X @ W^T`, `W ∈ {-1, 0, +1}`) and cold-DRAM benchmark suite for a future modular ternary inference engine on Apple Silicon.

## Core Architecture

Stores one logical weight matrix `W` in dual physical layouts inside a single zero-allocation struct (`DualTernaryLinear`):

1. **Layout A — Decode (`M < M*`):** Ultra-dense **Base-243** (5 trits/byte, `1.60` bpw) + flat FP16 scales (SoA, block size `160` = `32` bytes = two `uint4` loads → **~1.70 bpw**) and a `uint4` coalesced **2-bit SWAR** baseline (**~2.10 bpw**), both with `M_TILE = 1, 2, 4, 8` specialization and selective software-pipelined `uint4` prefetch.
2. **Layout B — Prefill (`M >= M*`):**
   - **Metal 4.1 MPP (`mpp::tensor_ops::matmul2d`):** Automatically enabled on macOS 26/27+ (with automatic Metal 3.1 fallback):
     - `gemm_int4_mpp`: Exact block-160 `half × metal::int4b_format → float` (**~4.10 bpw**, `max_abs = 0.00000` vs CPU FP32).
     - `gemm_w4a8_mpp_perch`: Dynamic per-row INT8 activation quantization (`quantize_x_per_row_int8`) + `int8_t × metal::int4b_format → int32_t` (**~4.0 bpw**, BitNet b1.58 1 scale/row mode).
     - `gemm_w8a8_mpp_perch`: Dynamic per-row INT8 activation quantization + `int8_t × int8_t → int32_t` (**~8.0 bpw**, **up to 60.4 TOP/s end-to-end** on M5 Pro).
   - **Metal 3.1 fallback (`simdgroup_matrix<half, 8, 8>`):** Pre-swizzled `2-bit` and `int8` tiled GEMMs (`BM=64, BN=64, BK=32`, FP32 accumulation).

Also benchmarks directly against Apple's **`MPSMatrixMultiplication` (FP16)** (`mps_fp16_ref`).

## Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ternary_bench
uv run --offline --python /opt/anaconda3/bin/python3 --with matplotlib python3 scripts/plot.py --csv results.csv --out-dir plots
```

## Results — Apple M5 Pro (20 GPU cores, 48 GB Unified Memory, Metal 4.1)

- **DRAM Read Ceiling (`bw_read_ceiling`, 1024 MB):** **292.20 GB/s**
- **Verification:** **140 / 140 PASS** across `1005×1000`, `1024×1000`, `1024×1024`, and `4096×14336`. Both `gemm_int4_mpp` and `gemm_int8_mpp` report **`max_abs = 0.00000`** vs CPU FP32 reference. (`W4A8`/`W8A8` match CPU INT32 reference bit-exactly in FP16, `nrmse = 0.0040` vs FP32.)
- **Cold-DRAM Ring Timing:** Batched GPU timestamps (`GPUStartTime` / `GPUEndTime`) cycling across a `≥ 280 MB` ring of distinct weight layers to defeat SLC caching.

### Headline Numbers (Beating `MPSMatrixMultiplication` FP16 Across `M = 1..1024`)

| Shape (`N×K`) | `M*` | `M=1` `2-bit` | `M=1` `base243_lut` | `M=1` `MPS FP16` | `M=64` `w4a8` (`4.0 bpw`) | `M=64` `MPS FP16` | `M=512` `w8a8` (end-to-end) | `M=512` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | `16` | 66.6 µs (233 GB/s) | **64.2 µs (196 GB/s)** | 417.2 µs | **236.3 µs (31.8 TOP/s)** | 510.3 µs (14.7 TF/s) | **1.14 ms (52.7 TOP/s)** | 1.92 ms (31.3 TF/s) |
| `14336×4096` | `16` | **60.8 µs (258 GB/s)** | 65.1 µs (195 GB/s) | 420.6 µs | **191.1 µs (39.3 TOP/s)** | 492.6 µs (15.3 TF/s) | **0.99 ms (60.4 TOP/s)** | 1.86 ms (32.2 TF/s) |
| `5120×17408` | `16` | 96.6 µs (243 GB/s) | **96.4 µs (197 GB/s)** | 660.4 µs | **366.7 µs (31.1 TOP/s)** | 815.6 µs (14.0 TF/s) | **1.63 ms (55.9 TOP/s)** | 2.99 ms (30.5 TF/s) |

### Key Takeaways

- **Decode (`M=1..2`):** **`uint4` coalesced loads + hoisted scales + selective software prefetch** pushed `gemv_2bit` to **258.2 GB/s (88.4% of logical / 97.4% of actual DRAM ceiling)** — **6.9× faster than `MPS FP16`** (`60.8 µs` vs `420.6 µs` on `14336×4096`), and `gemv_base243_lut` to **64.2 µs / 196 GB/s** (**6.5× faster than `MPS FP16`** at **1.70 bpw**).
- **Mid-batch (`M=16..128`):** **`gemm_w4a8_mpp_perch`** (`quantize_x_per_row_int8` + `int8 × int4b_format → int32`, **4.0 bpw**) reaches **31.1–47.8 TOP/s**, beating `MPS FP16` by **2.16×–2.58× at `M=64`** and **1.55×–1.78× at `M=128`**. Exact block-160 **`gemm_int4_mpp`** hits **15.6–17.6 TF/s** (**2.6× faster** than Metal 3.1 `gemm_2bit_tiled`).
- **Prefill (`M=256..1024`):** **`gemm_w8a8_mpp_perch`** (`int8 × int8 → int32`) hits **52.7–60.4 TOP/s end-to-end** (including dynamic per-row INT8 quantization of `X`), beating `MPS FP16` by **1.73×–2.04×** (`3.38 ms` vs `6.90 ms` on `5120×17408, M=1024`).
- **Why Metal 3.1 capped at ~7.6 TF/s:** Isolated `1024×4096×4096` micro-probe confirmed `simdgroup_matrix<half,8,8> → float` caps at **7.63 TF/s** (and `→ half` at `0.79 TF/s`) on Apple M5 Pro under Metal 3.1, whereas Metal 4.1 `mpp::tensor_ops::matmul2d` unlocks the full **31.6 TF/s (FP16/INT4)** and **60+ TOP/s (INT8)** Neural Accelerator pipelines.

## Plots

### Throughput & Bandwidth Sweep (`M = 1..1024`)

![DualTernaryLinear Sweep — Throughput and Effective Bandwidth vs M](plots/dual_ternary_sweep.png)

### Decode Speedup vs 2-bit GEMV (`M = 1..32`)

![Decode Speedup vs 2-bit GEMV](plots/decode_speedup_vs_2bit.png)
