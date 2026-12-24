# DualTernaryLinear (Apple Silicon / Metal 3.1 + Metal 4.1 MPP)

Foundational **C++20 + Metal** dual-layout ternary linear layer (`Y = X @ W^T`, `W ∈ {-1, 0, +1}`) and cold-DRAM benchmark suite for a future modular ternary inference engine on Apple Silicon.

## Core Architecture

Stores one logical weight matrix `W` in dual physical layouts inside a single zero-allocation struct (`DualTernaryLinear`), with two allocation modes:
- `LayoutMode::ProductionMinimal`: allocates **only** the active decode + prefill buffers (e.g., `Base-243` + `int4_mpp` + scales = **5.81–5.89 bpw**, **2.72×–2.75× smaller than FP16**).
- `LayoutMode::BenchmarkAll`: allocates all layouts simultaneously so every kernel can be benchmarked against the same logical matrix.

Layouts:
1. **Layout A — Decode (`M < M*`):**
   - `gemv_base243_lut`: Base-243 (5 trits/byte, `1.60` bpw) + flat FP16 block-160 scales (**~1.70 bpw**). Fastest at `M=1` on wide-`K` projections (`4096×14336`, `5120×17408`).
   - `gemv_2bit`: `uint4` coalesced SWAR 2-bit baseline (`~2.10` bpw + row alignment). Fastest at `M=1` on `14336×4096` (`280.7 GB/s`, **97% of DRAM ceiling**) and consistently beats Base-243 at `M=2..4`.
   - Both kernels specialize `M_TILE = 1, 2, 4, 8` and use selective software-pipelined `uint4` prefetch.
2. **Layout B — Prefill (`M >= M*`):**
   - **Exact block-160 contract (Metal 4.1 MPP, macOS 26/27+):** `gemm_int4_mpp` (`half × metal::int4b_format → float`, **~4.10 bpw**, `max_abs = 0.00000`) and `gemm_int8_mpp` (`half × int8_t → float`, **~8.10 bpw**).
   - **Per-channel BitNet b1.58 contract (1 scale/row, Metal 4.1 MPP):**
     - `gemm_int4_mpp_perch` (`half × int4b_format → float`, **~4.0 bpw**, exact `nrmse = 0.00001`).
     - `gemm_w4a8_mpp_perch` (`quantize_x_per_row_int8` + `int8_t × int4b_format → int32_t`, **~4.0 bpw**, `nrmse = 0.00394` vs FP32).
     - `gemm_w8a8_mpp_perch` (`quantize_x_per_row_int8` + `int8_t × int8_t → int32_t`, **~8.0 bpw**, `nrmse = 0.00394` vs FP32).
   - **Metal 3.1 fallback (`simdgroup_matrix<half, 8, 8>`):** Pre-swizzled `2-bit` and `int8` tiled GEMMs (`BM=64, BN=64, BK=32`, FP32 accumulation).

Also benchmarks directly against cached **`MPSMatrixMultiplication` (FP16)** (`mps_fp16_ref`).

## Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ternary_bench
uv run --offline --python /opt/anaconda3/bin/python3 --with matplotlib python3 scripts/plot.py --csv results.csv --out-dir plots
```

## Results — Apple M5 Pro (20 GPU cores, 48 GB Unified Memory, Metal 4.1)

- **DRAM Read Ceiling (`bw_read_ceiling`, 1024 MB):** **289.30 GB/s**
- **Verification:** **164 / 164 PASS**
  - **140 / 140** block-160 tests (`gemm_int4_mpp` and `gemm_int8_mpp`: `max_abs = 0.00000` vs CPU FP32 across `1005×1000`, `1024×1000`, `1024×1024`, `4096×14336`).
  - **24 / 24** per-channel tests (`gemm_int4_mpp_perch`: `nrmse = 0.00001`; `gemm_w4a8_mpp_perch` & `gemm_w8a8_mpp_perch`: `nrmse = 0.00394–0.00397` vs FP32).
- **Cold-DRAM Ring Timing & Calibration:** Batched GPU timestamps (`GPUStartTime` / `GPUEndTime`) over a `≥ 280 MB` ring of distinct weight layers. `calibrate_crossover(64, &ring)` runs on the cold ring against `min(gemv_2bit, decode_kernel_)`. `MPSMatrixMultiplication` objects are cached per `(M, N, K)`.
- **Measured `ProductionMinimal` Footprint (`Base-243` + `int4_mpp` + scales):** `42.76 MB (5.83 bpw)` for `4096×14336`, `43.24 MB (5.89 bpw)` for `14336×4096`, `64.74 MB (5.81 bpw)` for `5120×17408`.

### Exact Block-160 Mode vs `MPSMatrixMultiplication` (FP16)

| Shape (`N×K`) | Cold `M*` | `M=1` `2-bit` | `M=1` `base243_lut` | `M=1` `MPS FP16` | `M=16` `int4_mpp` | `M=16` `MPS FP16` | `M=32` `int4_mpp` | `M=32` `MPS FP16` | `M=1024` `int4_mpp` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | `16` | 68.4 µs (234 GB/s) | **64.2 µs (196 GB/s)** | 428.8 µs | **380.9 µs** | 433.3 µs | 439.0 µs (8.6 TF/s) | **437.2 µs (8.6 TF/s)** | 7.37 ms (16.3 TF/s) | **4.06 ms (29.6 TF/s)** |
| `14336×4096` | `16` | **61.6 µs (281 GB/s)** | 65.0 µs (196 GB/s) | 413.3 µs | **298.4 µs** | 417.3 µs | **322.2 µs (11.7 TF/s)** | 473.3 µs (7.9 TF/s) | 6.93 ms (17.4 TF/s) | **3.77 ms (31.9 TF/s)** |
| `5120×17408` | `16` | 100.2 µs (240 GB/s) | **96.8 µs (197 GB/s)** | 659.9 µs | **510.1 µs** | 660.5 µs | **508.9 µs (11.2 TF/s)** | 695.4 µs (8.2 TF/s) | 11.86 ms (15.4 TF/s) | **7.08 ms (25.8 TF/s)** |

### Per-Channel BitNet b1.58 Mode (1 scale/row, Dynamic INT8 `X` Quantization Included)

| Shape (`N×K`) | `M=64` `w4a8` (`4.0 bpw`) | `M=64` `MPS FP16` | `M=128` `w4a8` | `M=128` `MPS FP16` | `M=512` `w8a8` | `M=512` `MPS FP16` | `M=1024` `w8a8` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | **240.3 µs (31.3 TOP/s)** | 526.9 µs (14.3 TF/s) | **377.7 µs (39.8 TOP/s)** | 597.3 µs (25.2 TF/s) | **1.15 ms (52.2 TOP/s)** | 1.96 ms (30.7 TF/s) | **2.22 ms (54.2 TOP/s)** | 4.06 ms (29.6 TF/s) |
| `14336×4096` | **192.1 µs (39.1 TOP/s)** | 500.4 µs (15.0 TF/s) | **315.2 µs (47.7 TOP/s)** | 562.3 µs (26.7 TF/s) | **1.01 ms (59.7 TOP/s)** | 1.88 ms (31.9 TF/s) | **2.02 ms (59.6 TOP/s)** | 3.77 ms (31.9 TF/s) |
| `5120×17408` | **368.8 µs (30.9 TOP/s)** | 822.7 µs (13.9 TF/s) | **579.3 µs (39.4 TOP/s)** | 935.2 µs (24.4 TF/s) | **1.64 ms (55.5 TOP/s)** | 3.01 ms (30.3 TF/s) | **3.43 ms (53.2 TOP/s)** | 7.08 ms (25.8 TF/s) |

### Honest Trade-offs & Root-Cause Notes

- **Block-160 exact `int4_mpp` vs `MPS FP16` at large `M`:** At `M=128..1024`, exact block-160 `gemm_int4_mpp` (~15.4–17.4 TF/s) is **~1.8×–1.9× slower than `MPS FP16`** because applying per-160 scales inside the `K` loop requires a second `cooperative_tensor<float>` (`tmp`). Removing blockwise scales (per-channel BitNet b1.58 contract) recovers full Neural Accelerator speed: `gemm_w4a8_mpp_perch` beats `MPS FP16` by **2.2×–2.6× at `M=64`**, and `gemm_w8a8_mpp_perch` hits **53–60 TOP/s end-to-end** (**1.8×–2.1× faster than `MPS FP16` at `M=512..1024`**).
- **`gemv_2bit` vs `gemv_base243_lut`:** `gemv_base243_lut` wins at `M=1` on wide-`K` layers (`64.2 vs 68.4 µs` on `4096×14336`, `96.8 vs 100.2 µs` on `5120×17408`), while `gemv_2bit` wins at `M=1` on `14336×4096` (`61.6 vs 65.0 µs`, **280.7 GB/s = 97% of DRAM ceiling**) and consistently beats Base-243 at `M=2..4`.
- **Known limits:** `gemv_base243_tmac` remains slower than `gemv_2bit` / `gemv_base243_lut` due to stride-32 byte loads and register pressure (`wb[32]` + `acc[32]`). `Metal 3.1 simdgroup_matrix<half,8,8> → float` caps at **7.63 TF/s** on Apple M5 Pro (confirmed via isolated `1024×4096×4096` micro-probe), whereas Metal 4.1 `mpp::tensor_ops::matmul2d` unlocks **31.6 TF/s (FP16/INT4)** and **60+ TOP/s (INT8)**.

## Plots

### Throughput & Bandwidth Sweep (`M = 1..1024`)

![DualTernaryLinear Sweep — Throughput and Effective Bandwidth vs M](plots/dual_ternary_sweep.png)

### Decode Speedup vs 2-bit GEMV (`M = 1..32`)

![Decode Speedup vs 2-bit GEMV](plots/decode_speedup_vs_2bit.png)

## Modular Transformer Block v0.1 (`ternary_block_bench`)

Zero-allocation `TernaryTransformerBlock` (`include/ternary/transformer_block.hpp`, `src/transformer_block.mm`, `shaders/block_ops.metal`) composes a full layer inside a **single `MTLComputeCommandEncoder`**:
`RMSNorm → (optional fused rmsnorm_quantize_int8) → fused QKV → split QKV → RoPE → KV-cache append → online-softmax GQA causal attention → optional SubLN → O → residual → RMSNorm → fused Gate+Up → SwiGLU/ReLU² → optional SubLN → Down → residual`.

- **Verification:** **8 / 8 PASS** vs CPU FP32 reference (including live KV-cache with `pos_offset > 0`, both `BitNet ReLU² + SubLN` and `Llama SwiGLU`, and fused `W4A8`/`W8A8` paths):
  - `BitNet (ReLU² + SubLN)`: `nrmse = 0.00090–0.00101`
  - `Llama (SwiGLU)`: `nrmse = 0.00048–0.00059`
  - `BitNet-W4A8-Fused` / `W8A8-Fused`: `nrmse = 0.02013` | `Llama-W8A8`: `nrmse = 0.01246`

### Cold-DRAM Ring Layer Budget (Transformer Blocks Only, Excluding `embed` / `lm_head` / Sampling)

```bash
./build/ternary_block_bench
```

| Model Config (`ProductionMinimal`) | Weights / Layer (Total) | `M=1` Decode (`pos=128`) | `M=4` Decode | `M=128` Prefill | `M=256` Prefill | `M=512` Prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BitNet-b1.58-2B-4T** (30L, `W4A8`, `ReLU²+SubLN`) | 54.20 MB (**1.63 GB**) | **123.2 µs/L** (3.70 ms, **270.5 tok/s**) | 207.1 µs/L (**643.7 tok/s**) | 534.0 µs/L (**7,990 tok/s**) | 1.12 ms/L (**7,614 tok/s**) | 2.66 ms/L (**6,416 tok/s**) |
| **Llama-3-8B Ternary** (32L, `W8A8`, `SwiGLU`) | 286.43 MB (**9.17 GB**) | **266.4 µs/L** (8.52 ms, **117.3 tok/s**) | 528.8 µs/L (**236.4 tok/s**) | 1.52 ms/L (**2,632 tok/s**) | 2.58 ms/L (**3,106 tok/s**) | 5.73 ms/L (**2,793 tok/s**) |

- **Fused `rmsnorm_quantize_int8` ablation:** Slightly improves `Llama-3-8B` at `M=32..256` (`1175.5 → 1161.1 µs/L` at `M=32`, `2581.6 → 2575.4 µs/L` at `M=256`) and is neutral (`±1–4 µs`) on `2B-4T`, showing that `M ≥ 32` prefill is now dominated by attention and matmul rather than RMSNorm traffic.

## End-to-End Live Inference (`microsoft/BitNet-b1.58-2B-4T`)

Full zero-framework C++20 + Metal 4.1 LLM runner (`src/llm_main.mm`, `scripts/convert_bitnet.py`, `scripts/run_bitnet.py`) — `embed_lookup_f16 → 30 × TernaryTransformerBlock (per-layer KV cache) → final rmsnorm → tied FP16 lm_head (128,256 vocab) → GPU argmax_f32`.

```bash
python3 scripts/convert_bitnet.py --model-dir <hf-snapshot> --out models/bitnet-2b-4t.loct
python3 scripts/run_bitnet.py --prompt "The capital of France is" --max-new 48
```

### Real-World Apple M5 Pro Progression (Live `BitNet-b1.58-2B-4T`, incl. 128k `lm_head` + Sampling)

All runs use a single hot `shared_ws` across all 30 layers (per-layer KV cache swapped in `O(1)`), `W4A8` Metal 4.1 MPP prefill (`M >= 16`), and zero-alloc `encode()` inside a single `MTLCommandBuffer` per token:

| Configuration | Active Weights + LM Head | TTFT | Decode Latency | **End-to-End Speed** |
| --- | ---: | ---: | ---: | ---: |
| `fp16` `lm_head` + `2-bit` decode | 1.63 GB + 0.66 GB = 2.29 GB | 21.15 ms (6 tok) | 6.65 ms/tok | **150.3 tok/s** |
| `q8` `lm_head` + `2-bit` decode | 1.63 GB + 0.33 GB = 1.96 GB | 19.89 ms (6 tok) | 5.49 ms/tok | **182.0 tok/s** |
| `q8` `lm_head` + `base243` decode | 1.52 GB + 0.33 GB = 1.85 GB | **17.00 ms** (6 tok) | 5.24–5.36 ms/tok | **186.6–190.8 tok/s** |
| **`q4` `lm_head` + `base243` decode** | **1.52 GB + 0.16 GB = 1.68 GB** | **11.98 ms** (6 tok) | **4.68–4.78 ms/tok** | **209.0–213.7 tok/s** |

- **Model Load Time:** **2.79–3.21 s**
- **Sampling & Chat CLI:** Supports `--lm-head q4|q8|fp16`, `--decode-mode base243|2bit`, `--temp`, `--top-p`, `--seed` (auto-undoing `0.125×` residual scaling so temperature matches true logits), and `--chat`.
- **Parity vs PyTorch FP32 reference:** First token `' Paris'` logit = **`2.314`** vs expected `18.63 × 0.125 = 2.329` (**0.6% delta** across all 30 real layers).
- **Numerical Stability Discovery (Why `BitNet-2B-4T` overflows naive FP16):**
  - On real weights, `relu(gate)² * up` hits **`8.29 × 10⁹`** in Layer 0, and residual streams reach **`132,167`** (> FP16 max `65,504`) in Layers 20–29.
  - Solved cleanly with **zero extra memory/dtype cost**: (1) **`ffn_act_subnorm_f16`** fuses `ReLU²/SwiGLU` + `ffn_sub_norm` strictly in FP32 (using max-abs scaling so even `>10²⁰` cannot overflow), and (2) **`0.125×` (`2⁻³`) residual scaling** on `embed_tokens`, `o_proj`, and `down_proj` (with `eps' = eps / 64`), exploiting `RMSNorm` scale invariance.

### Sample Generations (`q4` `lm_head` + `base243`, `209–214 tok/s`)

```text
> The capital of France is Paris. Paris is a city in France, and it is known for its beautiful architecture, delicious food, and rich history. It is also a popular destination for tourists from all over the world.

> In 1969, Apollo 11 astronauts Neil Armstrong and Buzz Aldrin became the first humans to set foot on the moon. The mission was a major scientific and technological achievement, and it marked a significant milestone in human history.
```
