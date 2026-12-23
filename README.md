# DualTernaryLinear (Apple Silicon / Metal)

Foundational **C++20 + Metal** dual-layout ternary linear layer (`Y = X @ W^T`, `W ∈ {-1, 0, +1}`, blockwise FP16 scales with block size `160`) and cold-DRAM benchmark suite for a future modular ternary inference engine on Apple Silicon.

## Core Architecture

Stores one logical weight matrix `W` in two physical layouts inside a single zero-allocation struct (`DualTernaryLinear`):

1. **Layout A — Decode (`M < M*`):** Ultra-dense **Base-243** (5 trits/byte, `1.60` bpw) + flat FP16 scales (SoA, block size `160` = `32` bytes = two `uint4` loads, `+0.10` bpw → **~1.70 bpw** total). Rows along `K` are padded with byte `121` (`0x79`, encoding `(0,0,0,0,0)`). Both `gemv_2bit` and `gemv_base243_lut` use `M_TILE = 1, 2, 4, 8` template specialization so register pressure scales strictly with batch size.
2. **Layout B — Prefill (`M >= M*`):** Pre-swizzled tiled layouts for `simdgroup_matrix<half, 8, 8>` with FP32 accumulation (`BM=64, BN=64, BK=32`, exact divisor of `160` so FP16 scales fold bit-exactly during unpack into `threadgroup half`):
   - **Pre-swizzled `2-bit`** (4 weights/byte, `~2.10` bpw) — recommended default.
   - **Pre-swizzled `int8`** (`~8.10` bpw) — comparison baseline.

Also includes an external **`MPSMatrixMultiplication` (FP16)** reference baseline (`mps_fp16_ref`) to benchmark honestly against Apple's tuned GPU GEMM ceiling.

## Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ternary_bench
uv run --offline --python /opt/anaconda3/bin/python3 --with matplotlib python3 scripts/plot.py --csv results.csv --out-dir plots
```

## Results — Apple M5 Pro (20 GPU cores, 48 GB Unified Memory)

- **Verification:** **112 / 112 PASS** (including `mps_fp16_ref`) across `1005×1000`, `1024×1000`, `1024×1024`, and `4096×14336`.
- **Cold-DRAM Ring Timing:** Batched GPU timestamps (`GPUStartTime` / `GPUEndTime`) cycling across a `≥ 280 MB` ring of distinct weight layers to defeat SLC caching.
- **External Compute Ceiling (`MPSMatrixMultiplication` FP16):** peaks at **32.35 TFLOP/s** (`14336×4096, M=1024`).
- **DRAM Read Ceiling (`bw_read_ceiling`, 1024 MB):** **283.93 GB/s**.

| Shape (`N×K`) | `M=1` `2-bit` | `M=1` `base243_lut` | `M=1` `MPS FP16` | `M=2` `2-bit` | `M=2` `base243_lut` | `M=2` `MPS FP16` | `M=1024` `gemm_2bit` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | 89.8 µs (173 GB/s) | **77.5 µs** (162 GB/s) | 430.0 µs | **107.7 µs** (144 GB/s) | 127.7 µs (99 GB/s) | 429.2 µs | 19.13 ms (6.29 TF/s) | **4.12 ms (29.19 TF/s)** |
| `14336×4096` | **73.3 µs** (214 GB/s) | 77.9 µs (163 GB/s) | 422.3 µs | **85.7 µs** (184 GB/s) | 111.5 µs (114 GB/s) | 416.2 µs | 18.13 ms (6.63 TF/s) | **3.72 ms (32.35 TF/s)** |
| `5120×17408` | 143.4 µs (164 GB/s) | **127.9 µs** (149 GB/s) | 669.5 µs | **157.7 µs** (149 GB/s) | 198.6 µs (96 GB/s) | 686.1 µs | 28.86 ms (6.32 TF/s) | **7.23 ms (25.23 TF/s)** |

### Key Takeaways

- **Decode (`M=1..8`) beats `MPSMatrixMultiplication` by 4×–5.8×:**
  - `M=1`: **5.76×** faster than MPS FP16 on `14336×4096` (`73.3 µs` vs `422.3 µs`), **5.55×** on `4096×14336` (`77.5 µs` vs `430.0 µs`), and **5.23×** on `5120×17408` (`127.9 µs` vs `669.5 µs`).
  - `M=2`: `M_TILE=1/2/4/8` specialization brought `gemv_2bit` down to **`85.7 µs`** on `14336×4096` (only +17% over `M=1`!), **`107.7 µs`** on `4096×14336`, and **`157.7 µs`** on `5120×17408` (only +10% over `M=1`!).
- **Why custom prefill GEMMs cap at ~7.3–7.6 TFLOP/s (Root-Cause Micro-Probe):**
  - Isolated `1024×4096×4096` micro-probe on Apple M5 Pro (`MTLLanguageVersion3_1`, `simdgroup_matrix`):
    - `simdgroup_matrix<half,8,8> → float` (tiled `BK=32`): **4.71 ms (7.29 TFLOP/s)**
    - `simdgroup_matrix<half,8,8> → float` (direct load, no `threadgroup`): **4.51 ms (7.63 TFLOP/s)**
    - `simdgroup_matrix<half,8,8> → half` (FP16 acc): **43.76 ms (0.79 TFLOP/s)**
    - `MPSMatrixMultiplication` (FP16): **1.10 ms (31.15 TFLOP/s)**
  - This proves the ~4× gap vs MPS is **not** bit-unpacking, bank conflicts, or `threadgroup` barriers — neither `4-SG`, `8-SG`, single-buffer, nor double-buffer crosses **~7.6 TFLOP/s** under Metal 3.1 `simdgroup_matrix` on M5 Pro. Reaching `25–32+ TFLOP/s` requires moving Prefill Layout B to **Metal 4 `mpp::tensor_ops` / `matmul2d`** (or Apple M5 Neural Accelerators).
- **Plots:** [dual_ternary_sweep.png](plots/dual_ternary_sweep.png) and [decode_speedup_vs_2bit.png](plots/decode_speedup_vs_2bit.png).
