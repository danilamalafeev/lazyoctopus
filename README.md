<div align="center">

# Ternary Metal Engine

**Zero-framework C++20 + Metal 3.1 / Metal 4.x MPP inference engine for ternary LLMs (`1B → 27B`) on Apple Silicon.**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-0F766E.svg?style=flat-square)](CMakeLists.txt)
[![Metal](https://img.shields.io/badge/Metal-3.1%20%2B%204.x%20MPP-0284C7.svg?style=flat-square)](shaders/)
[![Apple Silicon](https://img.shields.io/badge/Hardware-Apple%20M5%20Pro%20(48%20GB)-1E293B.svg?style=flat-square)](#requirements--compatibility)
[![Verification](https://img.shields.io/badge/Tests-265%20%2B%2014%20PASS-16A34A.svg?style=flat-square)](#quick-start)
[![Dependencies](https://img.shields.io/badge/Runtime-Zero%20External%20Deps-D97706.svg?style=flat-square)](#architecture)

**`423 tok/s`** on `1B` · **`401 tok/s`** on `1.7B` · **`324 tok/s`** on `BitNet-2B-4T` · **`199 tok/s`** on `4B` · **`127 tok/s`** on `8B` (`1.7B→8B` SpecDec) · **`59.1 tok/s`** on **`27B` Adaptive MTP @ 2K** · **`671 tok/s`** 27B prefill @ 512 · **`1.29–1.54×` vs MLX prefill (512–8K)** · **`1.45–1.90×` vs MLX long-context Adaptive MTP (2K–8K)** · **`2.15×` vs `llama.cpp` `Q4_K_M`**

</div>

---

![Apple M5 Pro Ternary Scaling Ladder & 27B Stage 10 Prefill/Long-Context Decode](plots/scaling_ladder_m5pro.png)

> All throughput numbers are measured **live end-to-end** on an **Apple M5 Pro** (20 GPU cores, 48 GB Unified Memory, **289.30 GB/s** measured `bw_read_ceiling` over 1 GB), including embedding lookup, full layer stack, KV/GDN state updates, `lm_head`, and GPU argmax. Both **GPU** (`GPUStartTime`/`GPUEndTime`) and **wall-clock** `tok/s` are reported honestly. Stage 10 results below are the current long-context/prefill headline for `Ternary-Bonsai-2.5-27B`; the per-model ladder row for 27B (`32.8` Base / `57.5` MTP, `pp128`) is the short-prompt benchmark.

---

## Live End-to-End Scaling Ladder (`1B → 27B`)

| Model | Engine & Architecture | Active Weights + `lm_head` | Disk | Load | **Decode (GPU / Wall)** | Prefill (`pp128`) | FP32 Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`tiiuae/Falcon-E-1B-Instruct`** | `ternary_llm` · 24L Llama · `base243` + `q4` (`d=4`) | 1.14 + 0.03 GB | 1.86 GB | 1.97 s | **423.6 / 422.6 tok/s** | **5,641–6,649 tok/s** | `16430 (' Paris')` |
| **`prism-ml/Ternary-Bonsai-1.7B`** | `ternary_llm` · 28L Qwen3 · `g128 NOSX` (`d=8`) | **0.37 + 0.08 GB** | 457 MB | **0.18 s** | **401.3 / 399.0 tok/s** | **6,293 tok/s** (`20.3 ms`) | `12095 (' Paris')` |
| **`microsoft/BitNet-b1.58-2B-4T`** | `ternary_llm` · 30L ReLU² + SubLN · `base243` + `q4` (`d=4`) | 1.49 + 0.16 GB | 2.60 GB | 3.07 s | **324.2 / 323.5 tok/s*** | `5,050 tok/s` (`pp1024`) | `2.314 vs 2.329` (0.6%) |
| **`prism-ml/Ternary-Bonsai-4B`** | `ternary_llm` · 36L Qwen3 · `g128 NOSX` (`d=4`) | **0.97 + 0.10 GB** | 1.07 GB | **0.22 s** | **198.5 / 198.1 tok/s** | **2,297 tok/s** (`55.7 ms`) | `12095 (' Paris')` |
| **`prism-ml/Ternary-Bonsai-2-4B`** | `bonsai2_llm` · 24 GDN + 8 Attn · `had=512` (`d=4`) | 0.95 + 0.17 GB | 1.13 GB | **0.21 s** | **151.6 / 151.4 tok/s** | **1,952 tok/s** (`65.6 ms`) | Top-5 exact (`11751: 13.281`) |
| **`prism-ml/Ternary-Bonsai-8B`** | `ternary_llm` · 36L Qwen3 · `g128 NOSX` (`d=4`) | **1.85 + 0.17 GB** | 2.18 GB | **0.43 s** | **114.8 / 114.7 tok/s** | **1,362 tok/s** (`94 ms`) | `12095 (' Paris')` |
| **`prism-ml/Ternary-Bonsai-2.5-27B`** | `bonsai2_llm` · 48 GDN + 16 Attn · `had=1024` (`q35_mpp`) | 6.46 + 0.34 GB | 7.20 GB | **1.26 s** | **32.8 / 32.7 tok/s** | **383.5 tok/s** (`334 ms`) | `11751 (' Paris', 16.187)` |
| **`Ternary-Bonsai-2.5-27B + MTP v2`** | + Q4 `g32` draft head (`adaptive K∈{1,2}`, zero-copy GDN) | +0.27 GB | +266 MB | 1.39 s | **51.5–57.5 / 50.4–56.3 tok/s** | `TTFT(34): 217.5 ms` (+MTP) | **12 / 12 EXACT** |

*\*At `pos=1024` with Split-KV Flash-Decoding, `BitNet-2B-4T` sustains **`230.7 / 226.3 tok/s`** and `Bonsai-8B` sustains **`102.1 / 101.8 tok/s`** (`+1.08 ms` over `pos=0`).*

> Every PrismML Bonsai checkpoint (`1.7B`, `4B`, `8B`, `2-4B`, `2.5-27B`) verified strictly symmetric ternary across all tensors (`max|bias + scale| = 0.000000`). `Ternary-Bonsai-8B` with cross-model `1.7B→8B` SpecDec `K=2` reaches **`126.8 GPU / 122.8 Wall tok/s`** vs `113.5 / 113.3` base in the Stage 10 SpecDec suite (`1.117× / 1.084×`, `64/64` exact greedy parity — see Stage 8–10 additions below). The 27B decode/prefill rows above are short-prompt / `pp128`; see Stage 10 below for long-context `2K–8K` results.

---

## Stage 10 vs Official Apple MLX on `Ternary-Bonsai-2.5-27B`

Same **Apple M5 Pro (20 GPU cores, 48 GB Unified Memory)**, identical deterministic token-id prompts, greedy `temp=0`, official `mlx-vlm 0.7.4` + PrismML's bundled runtime (`mlx 0.32.3`, `mlx_lm 0.31.3`, Python 3.12.7). **Full 10/10 sweep** across prefill `pp512–pp8192` and long-context decode `pos2048 / pos4096 / pos8192` (Base + Adaptive MTP), with **exact greedy token parity on every case**: prefill `8/8` tokens, decode `32/32` tokens, and ours Base vs Adaptive MTP `32/32` tokens.

![Stage 10: Ours vs Official Apple MLX on Apple M5 Pro](plots/mlx_stage10_m5pro.png)

### Prefill (`pp512`–`pp8192`, `max-new 8`)

| Prompt | Ours prefill (`tok/s`) | Ours TTFT | MLX prefill (`tok/s`) | MLX TTFT | **Ours / MLX** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`pp512`** | **671.30** | 762.7 ms | 435.51 | 1175.6 ms | **`1.54×`** |
| **`pp2048`** | **646.37** | 3168.5 ms | 441.88 | 4634.7 ms | **`1.46×`** |
| **`pp4096`** | **605.58** | 6763.8 ms | 432.05 | 9480.3 ms | **`1.40×`** |
| **`pp8192`** | **536.98** | 15255.7 ms | 415.66 | 19708.3 ms | **`1.29×`** |

**`1.29×–1.54×` faster prefill across 512–8K tokens.** Ours TTFT is GPU command-buffer time (prefill + last-token `lm_head`/argmax); MLX TTFT is synced wall time (input prep + single-pass prefill + first token) — see methodology caveats below.

### Long-context decode (`pos2048`–`pos8192`, `max-new 32`)

| Position | Mode | Ours GPU (`tok/s`) | Ours Wall (`tok/s`) | MLX (`tok/s`) | **GPU / MLX** | **Wall / MLX** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `pos2048` | Base | 31.30 | 31.20 | 28.91 | `1.083×` | `1.079×` |
| `pos2048` | **Adaptive MTP `K∈{1,2}`** | **59.10** | **57.90** | 40.65 (bs3, `K=2`) | **`1.454×`** | **`1.424×`** |
| `pos4096` | Base | 30.40 | 30.30 | 28.37 | `1.072×` | `1.068×` |
| `pos4096` | **Adaptive MTP `K∈{1,2}`** | **54.40** | **53.40** | 35.94 (bs3, `K=2`) | **`1.514×`** | **`1.486×`** |
| `pos8192` | Base | 28.60 | 28.60 | 27.15 | `1.053×` | `1.053×` |
| `pos8192` | **Adaptive MTP `K∈{1,2}`** | **50.10** | **49.20** | 26.36 (bs3, `K=2`) | **`1.901×`** | **`1.867×`** |

- **`1.45×–1.90×` faster long-context Adaptive MTP decode (2K–8K)**; Base decode `1.053×–1.083×` GPU / `1.053×–1.079×` Wall.
- MLX MTP uses the bundled PrismML v2 head with fixed block sizes 2 (`K=1`) and 3 (`K=2`); the best MLX block `bs3 / K=2` is shown (MLX `bs2`: `30.23 / 29.12 / 23.25 tok/s` at 2K/4K/8K). Ours uses adaptive `K∈{1,2}` (`--draft-k 0`, threshold `2.0`): acceptance `21/21` (100.0%) at 2K, `20/21` (95.2%) at 4K, `20/22` (90.9%) at 8K (`2.82 / 2.58 / 2.58` tok/round).

### Memory & load

| Metric | Ours | MLX |
| --- | ---: | ---: |
| Max RSS (`/usr/bin/time -l`) | **8.325 GB** | 9.721 GB |
| MLX allocator peak (`mx.get_peak_memory()`) | — | 23.547 GB |
| MLX active memory (`mx.get_active_memory()`) | — | 8.839 GB |
| Weights load (base) | 1.400 s | 0.496 s |
| Weights load + MTP head | 1.460 s | 0.620 s |
| Processor build (tokenizer; separate) | — | 0.441 s |

**8.33 GB vs 9.72 GB max RSS / 23.55 GB MLX allocator peak** (MLX active memory `8.84 GB`). Ours uses less max RSS, while MLX loads weights + processor faster (`0.496 / 0.620 s` + `0.441 s` processor build vs our `1.400 / 1.460 s`).

### Methodology & caveats (transparent)

- **Official MLX runtime caveat:** `mlx_vlm 0.7.4` applies `lm_head` over the **full prefill hidden sequence** rather than last-token only (`Qwen3_5 LanguageModel` does not honor `logits_to_keep`), whereas our engine computes last-token `lm_head` only. MLX is measured **as-is** — this inflates MLX prefill TTFT and allocator peak (`23.547 GB` peak vs `8.839 GB` active).
- **Prefill paths differ:** MLX runs single-pass prefill (`prefill_step_size=None`; `mlx_vlm`'s default is 2048-token chunked) while ours uses Stage 10 chunked prefill (`C=512`) + OTF W8A8 MPP; prompt ids are deterministic `((i*1103515245+12345)%50000)+100` fed directly as token ids to both engines; greedy `temp=0`.
- **Fairness controls:** each MLX worker runs one untimed `stream_generate` warmup (`min(128, P)` tokens, `max_new ≥ 4`, same mode/block path) to absorb Metal/JIT compile (~1.35 s first-call bias observed otherwise); ours compiles shaders during model load before TTFT. EOS stopping is disabled with a never-stop callable so both emit exactly `max_new` tokens (HF EOS includes `248046`, the prompt's first generated token; our BQ35 header EOS is `248044`).
- **Timing definitions:** ours TTFT is GPU command-buffer time (prefill + `lm_head`/argmax); MLX TTFT is synced wall time (input prep + prefill + first token) because MLX exposes no separate GPU timer. Ours reports both GPU and wall decode; MLX is wall-only. Ours computes the MTP drafter prefill inside TTFT; MLX yields the first token before drafter prefill, which is therefore included in MLX MTP decode (a small one-time penalty to MLX). Ours load time is the binary's `Loaded ... in X s` (weights + optional MTP head); MLX load is `load_vl_model(load_processor=False)` + optional `load_mtp_head`, with processor/tokenizer build timed separately.
- **Memory:** `/usr/bin/time -l` max RSS for both processes; MLX also reports allocator peak and active memory. Total rows: ours `10/10` ok, MLX `13/13` ok.

---

## Earlier Short-Prompt Head-to-Head vs Official Apple MLX & `llama.cpp` (Stage 7)

> These are earlier **short-prompt** benchmarks (`64–96` generated tokens, Stage 7) kept for model coverage (`1.7B / 4B / 8B / 2-4B / 27B`). For the current 27B prefill (`512–8K`) and long-context decode (`2K–8K`) headline, see Stage 10 above.

Same **Apple M5 Pro (48 GB)**, identical models, prompts, and greedy (`temp=0`) token counts against:
- **Official Apple MLX:** `mlx-lm 0.31.3` (`mlx 0.32.2`) for `1.7B / 4B / 8B`, and `mlx-vlm` + PrismML's bundled `runtime/` (`mlx 0.32.3`) for `2-4B` and `2.5-27B` (Base + MTP v2).
- **`llama.cpp` Metal (`llama-bench`, build `7fe450e19` / `ggml 0.25.3`):** Ollama's exact inference backend (`ollama` CLI is not installed on this Mac, so `llama-bench` represents Ollama's upper bound without HTTP/runner overhead).

![Head-to-Head Comparison (Earlier Short-Prompt Benchmarks): Ours vs Official MLX and llama.cpp Metal](plots/vs_mlx_llamacpp_m5pro.png)

### Earlier Ours vs Official Apple MLX (short prompts)

| Model | Prompt / Mode | Official MLX (`tok/s` / Load) | Ours: GPU / Wall (`tok/s` / Load) | **Speedup vs MLX (GPU / Wall)** |
| --- | --- | ---: | ---: | ---: |
| **`Ternary-Bonsai-1.7B`** | Base (`64 tok`) | `338.7` / `0.35 s` | **401.3 / 399.0** / **`0.18 s`** | **`1.18×` / `1.18×`** (`1.9×` load) |
| **`Ternary-Bonsai-4B`** | Base (`64 tok`) | `171.9` / `0.39 s` | **198.5 / 198.1** / **`0.22 s`** | **`1.15×` / `1.15×`** (`1.8×` load) |
| **`Ternary-Bonsai-8B`** | Base (`64 tok`) | `105.0` / `0.48 s` | **114.8 / 114.7** / **`0.43 s`** | **`1.09×` / `1.09×`** (`1.1×` load) |
| **`Ternary-Bonsai-2-4B`** | Base (`64 tok`, `had=512`) | `117.8` / `1.15 s` | **151.6 / 151.4** / **`0.21 s`** | **`1.29×` / `1.29×`** (`5.5×` load) |
| **`Ternary-Bonsai-2.5-27B`** | `Apollo` Base (`64 tok`) | `29.8` / `1.35 s` | **32.8 / 32.8** / **`1.26 s`** | **`1.10×` / `1.10×`** |
| **`Ternary-Bonsai-2.5-27B`** | `Apollo` **MTP `K=1 / K=2 / Adapt`** | `36.8 / 33.7 / —` | **47.6 / 51.6 / 51.5** GPU (`46.6 / 50.5 / 50.4` wall) | **`1.40×` / `1.37×`** (`Adapt` vs `K=1`) |
| **`Ternary-Bonsai-2.5-27B`** | `Chat` Base (`96 tok`) | `29.2` | **32.6 / 32.6** | **`1.12×` / `1.12×`** |
| **`Ternary-Bonsai-2.5-27B`** | `Chat` **MTP `K=1 / K=2 / Adapt`** | `37.3 / 32.2 / —` | **48.1 / 49.9 / 51.5** GPU (`47.0 / 48.8 / 50.4` wall) | **`1.38×` / `1.35×`** (`Adapt` vs `K=1`) |
| **`Ternary-Bonsai-2.5-27B`** | `ChatCode` Base (`96 tok`) | `28.2` | **32.6 / 32.6** | **`1.16×` / `1.16×`** |
| **`Ternary-Bonsai-2.5-27B`** | `ChatCode` **MTP `K=1 / K=2 / Adapt`** | `40.8 / 43.5 / —` | **52.8 / 55.2 / 57.5** GPU (`51.7 / 54.0 / 56.3` wall) | **`1.32×` / `1.29×`** (`Adapt` vs `K=2`) |

### Earlier Ours vs `llama.cpp` Metal (Ollama Backend) on `Falcon-E-1B-Instruct`

| Runtime / Format | Footprint | Decode (`tg64`) | **Speedup (GPU / Wall)** | Prefill (`pp128`) |
| --- | ---: | ---: | ---: | ---: |
| `llama.cpp` `Q4_K_M` (Ollama default) | `996.6 MiB` | `196.2 ± 2.1 tok/s` | `1.00×` | `4,085.6 tok/s` |
| `llama.cpp` `Q2_K` | `626.5 MiB` | `257.0 ± 4.3 tok/s` | `1.00×` | `4,018.5 tok/s` |
| **Our `ternary_llm` (`base243` + `q4`, `d=4`)** | `1.14 + 0.03 GB` GPU | **423.6 / 422.6 tok/s** | **`2.16×` / `2.15×` vs `Q4_K_M`** · **`1.65×` / `1.64×` vs `Q2_K`** | **`5,641–6,649 tok/s`** (**`1.38–1.63×`**) |

- **Sweep across every model (`1B → 27B`, earlier short prompts):** In these short-prompt runs we beat official MLX on decode throughput (GPU *and* wall-clock) across every tested checkpoint (`1.7B`, `4B`, `8B`, `2-4B`, and `2.5-27B` Base + MTP; the earlier table also reported shorter load times), and beat `llama.cpp` Metal on both **decode (`1.64–2.15×`)** and **`pp128` prefill (`1.38–1.63×`)**. Stage 10 extends the 27B MLX sweep to long-context `2K–8K`: prefill **`1.29–1.54×`**, Adaptive MTP **`1.45–1.90×`**, Base decode **`1.053×–1.083×`** GPU. In Stage 10's separate load measurement MLX loads weights faster (`0.496 / 0.620 s` + `0.441 s` processor build vs our `1.400 / 1.460 s`), while our max RSS is lower (`8.325` vs `9.721 GB`) — see Memory & load above.
- **Earlier short-prompt prefill note (pre-Stage 10):** On `2.5-27B`, on-the-fly Metal 4.1 MPP (`q35_mpp.metal`) pushed base `TTFT(34)` from `442.6 → 205.4 ms` (`165.5 tok/s`, vs MLX `ChatCode` `173.8 tok/s`; `217.5 ms` with MTP draft prefill) and `pp128` to **`383.5 tok/s` (`333.8 ms`)** with zero duplicate Layout B memory. Stage 10's chunked prefill + OTF W8A8 MPP now delivers **`671.30 tok/s` at `pp512`** and **`536.98 tok/s` at `pp8192`** (see above).

---

## Architecture

One repository powers **two clean, zero-allocation C++20 + Metal engines** built on the same `DualTernaryLinear` core:

```mermaid
flowchart LR
    W["Logical Ternary Matrix W ∈ {-1, 0, +1}"]
    W -->|"LOCT v1 (dual-layout)"| A1["Layout A: Base-243 (1.7 bpw)<br/>Layout B: W4A8/W8A8 MPP (5.8 bpw)"]
    W -->|"LOCT v2 / BQ35 (single-layout)"| A2["2bit_g128 (2.1 bpw) ONLY<br/>+ OTF threadgroup half/int8 → MPP"]
    A1 --> E1["ternary_llm (LOCT v1)<br/>Falcon-E-1B · BitNet-2B-4T"]
    A2 --> E2["ternary_llm (LOCT v2)<br/>Bonsai 1.7B / 4B / 8B + cross-model SpecDec"]
    A2 --> E3["bonsai2_llm (BQ35 + BM2MTP)<br/>Bonsai 2-4B · 2.5-27B + MTP v2"]
```

- **Dual- vs Single-Layout Core (`DualTernaryLinear`):** **LOCT v1** (`Falcon-E-1B`, `BitNet-2B-4T`) stores both `base243` (decode) and pre-swizzled `int4`/`int8` MPP tiles (prefill, `5.81–5.89 bpw` `ProductionMinimal`) for `53–60 TOP/s` W8A8 prefill. **LOCT v2 & BQ35** (`Bonsai 1.7B/4B/8B/2-4B/2.5-27B`) store **only** `2bit_g128` (`2.1 bpw`) and unpack on-the-fly into a `16 KB` `threadgroup` tensor for Metal 4.x `mpp::tensor_ops::matmul2d` — FP16 half tiles for accuracy/fallback and INT8 tiles for W8A8 prefill — **zero duplicate weights** and instant loading. A single branch on `M < m_crossover` dispatches decode vs prefill with zero heap allocations.
- **Modular Transformer Block (`TernaryTransformerBlock`):** Encodes an entire layer (`RMSNorm → QKV → RoPE → KV append → GQA → optional SubLN → O → RMSNorm → Gate+Up → SwiGLU/ReLU² → Down`) inside a **single `MTLComputeCommandEncoder`**, with optional fused `rmsnorm_quantize_int8` and 2-layer fused residuals.
- **Hybrid `prism_hadamard_qwen35` Engine (`bonsai2_llm`):** Native Metal implementation of **Gated DeltaNet** (causal `conv1d k=4` + L2-norm + FP32 delta state + `RMSNormGated`), **gated Full Attention** (`hd=256`, partial RoPE `64`, sigmoid gate), **signed block FWHT** (`B=512/1024`), chunked prefill, 16-way batched Split-KV Flash-Decoding, and **MTP v2 speculative decoding** (`BM2MTP01` Q4 `g32` draft head).

### Stage 8–10 Architecture & Performance Additions

- **OTF W8A8 INT8 MPP prefill (`q35_int8row_mpp_bm128_bn64`, default for `M ≥ 8`):** unpacks the single-layout `2bit_g128` weights on-the-fly into a `16 KB` `threadgroup int8_t[64×256]` tile (within the 32 KB MPP cap; **no Layout B duplicate weights**), using a per-row W INT8 scale (`max_g(s[n,g])/127`) plus dynamic per-row INT8 activation quantization (`q35_quantize_x_row_int8`). Prefill: **`pp512 671–682`**, **`pp2048 646`**, **`pp4096 606`**, **`pp8192 537 tok/s`**. **Fidelity caveat:** approximate numerical equivalence, **not bit-identical to FP16 prefill**. Across 10 diverse prompts (Python/C++, math, English/Russian, 203–4096 tokens incl. 2K/4K outlier-prone): final-token logit NRMSE **`0.48–3.27%`**, max-abs **`0.09–1.45`**, cosine **`0.99947–0.99999`**, top-1 **`10/10`**, top-5 set equality **`8/10`** (all overlap ≥4/5), 32-token greedy exact **`8/10`** (`261/320`; divergences at generated token index 2 on `math_reasoning` and `long_4096_outlier_mix`). The audit-only `--prefill-fp16` flag forces the FP16 OTF MPP prefill fallback/verification path: measured **`480.3 / 467.2 / 435.4 tok/s`** on `512 / 2K / 4K` vs W8A8 **`~675 / 649 / 606`** (`1.39–1.42×` faster W8A8). Default W8A8 has **zero speed regression** verified via daemon (`pp512 678.2` vs `674.9` base, `pp2048 646.9` vs `647.8`, `pp4096 606.0` vs `606.3`, parity PASS; `unit_gates 265+14 PASS`; `bonsai2_pp300_parity` PASS).
- **Chunked prefill (`--prefill-chunk C`):** default `C=512` auto for `M > 512` multiples of 256 (`0` disables; global position offset across chunks, seamless GDN conv/SSM carryover, per-chunk final norm). Scratchpad work buffers shrink **`1001 → 125 MB`**; `pp4096` **`321.6 → 441.6 tok/s`** before W8A8 (`1.37×`); 8K `pp8192` **`15.27 s / 536.7 tok/s`**; peak RSS **`7.09 GB` Base / `7.94 GB` MTP at 8K**; chunked-vs-unchunked exact parity.
- **16-way Split-KV Flash-Decoding extended to batched `M = 1..4`** (shared K/V rows, causal offset, part `[M, nh, 16, 260]`) for long-context decode & Adaptive MTP at `pos ≥ 256` (Stage 8 16-split for `M=1 hd=256`; Stage 9 batched shared-K/V for `M=2..4`, `long_mtp 53.1 → 59.0 tok/s`, `1.111×`).
- **Tail-only MTP prefill:** one `qwen35_attn_kv_prolog` dispatch for all K/V rows + tail-pair attention / `o_proj` / FFN, eliminating the first-verify command-buffer launch stall: `pos4096` MTP Wall **`49.7 → 53.3 tok/s`** (`+7.2%`, `1.072×`), TTFT **`−1.33 s`** (`14.38 → 13.05 s`), GPU flat, exact parity.
- **Hardened OpenAI-compatible SSE server (`--serve <port>`):** **loopback-only `127.0.0.1` enforced** (`--bind` rejects non-loopback), `GET /health`, `GET /v1/models` (+`/v1/models/<id>`), `POST /v1/chat/completions` (SSE + non-streaming), HTTP caps (`413` on >8 MiB body, `431` on >100 headers / >8 KB line / >64 KB total, `501` on chunked), JSON depth/finite checks, client-disconnect abort, `stop` / `finish_reason` (stop vs length) / `usage` (`stream_options.include_usage`), `X-Prefix-Reused`; greedy `temp=0` (temperature/top_p accepted + ignored). Live multi-turn agentic test with a shared 4K system prefix: **`~34×` TTFT reuse speedup** (`213.9 ms` vs `7248 ms` = `33.89×`; `214.2 ms` vs `7316.8 ms` = `34.16×`), exact token parity vs full-prefill baseline, stop/usage PASS. Pipelined decode (`BONSAI2_SERVE_ASYNC_DEPTH` default `4`; `test_sse_overlap.sh` parity PASS, `1.021×` decode wall) + async GPU-blit prefix snapshots replacing the ~187 MB blocking host memcpy.
- **v2 fingerprinted prefix snapshots (`B2PFX002`):** `--save-prefix <file>` / `--load-prefix <file>` store 16 FullAttn KV rows + 48 GDN conv/SSM state; the v2 header adds an FNV-1a64 model fingerprint (BQ35 header + file size + sampled weight windows) verified on load, legacy v1 snapshots are rejected, the prompt must strictly extend the saved prefix, and prefix flags are not combinable with `--mtp` or `--serve`. Functional test `scripts/test_prefix_cache.sh` verifies bit-exact tokens with suffix-only prefill (earlier 512-prefix/512-suffix test recorded `1.93×` TTFT reuse).
- **`1.7B→8B` cross-model speculative decoding in `ternary_llm` (`--draft-model <1.7B.loct>`, `--spec-k K`):** shared Qwen3 tokenizer/vocab, NOSX g128 multi-row verify, shared-unpack `lm_head`, merged `M=2` catch-up. `K=2`: **`126.8 GPU / 122.8 Wall tok/s`** vs `113.5 / 113.3` base (**`1.117× / 1.084×`**; **`1.21× / 1.17×`** vs MLX `105.0`), **`66.1%` accept** (`37/56`, `2.25 tok/round`), **`64/64` exact greedy parity**; `K=3/4` are slower.

---

## `Ternary-Bonsai-2.5-27B` + MTP v2 Deep Dive

Stage 10 long-context results are in [Stage 10 vs Official Apple MLX](#stage-10-vs-official-apple-mlx-on-ternary-bonsai-25-27b) above: Base `31.30 / 30.40 / 28.60` GPU (`31.20 / 30.30 / 28.60` Wall) and Adaptive MTP `59.10 / 54.40 / 50.10` GPU (`57.90 / 53.40 / 49.20` Wall) at `pos2048 / 4096 / 8192`, with exact greedy parity vs MLX and between Base and Adaptive MTP on all 32-token rollouts.

### Earlier Short-Prompt Measurements (Stage 7; still current short-prompt numbers)

Measured live on `models/bonsai-2.5-27b.bq35` (`7.20 GB`) + `models/bonsai-2.5-27b-mtp.bm2` (`265.5 MB`) — **Stage 7 (`q35_mpp` + Adaptive `K∈{1,2}`, `12 / 12 EXACT` greedy parity):**

| Prompt | `TTFT` (base / +MTP) | Base `M=1` (GPU / Wall) | `K=1` (`M=2`, acc) | `K=2` (`M=3`, acc) | **`Adaptive K∈{1,2}`** (`k1/k2`, acc) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Apollo` (64 tok, `P=12`)** | `113.5 / 117.7 ms` | 32.8 / 32.8 tok/s | 47.6 / 46.6 tok/s (`73.0%`) | **51.6 / 50.5 tok/s** (`68.5%`) | **51.5 / 50.4 tok/s** (`19/12`, `74.4%`) |
| **`Chat` (96 tok, `P=23`)** | `118.2 / 126.2 ms` | 32.6 / 32.6 tok/s | 48.1 / 47.0 tok/s (`72.7%`) | 49.9 / 48.8 tok/s (`63.1%`) | **51.5 / 50.4 tok/s** (`21/24`, `72.5%`) |
| **`ChatCode` (96 tok, `P=23`)** | `118.4 / 123.3 ms` | 32.6 / 32.6 tok/s | 52.8 / 51.7 tok/s (`90.0%`) | 55.2 / 54.0 tok/s (`75.0%`) | **57.5 / 56.3 tok/s** (`8/30`, `83.8%`) |
| **`Chat` Sampling (`T=0.7, p=0.9`)** | `127.0 ms` (+MTP) | — | **48.3 / 46.7 tok/s** (`88.2%`, `1.85 tok/r`) | — | FP32 exact rejection sampling |

*(Thresholds: `--adapt-thresh 2.0` for `Apollo`, `3.0` for `Chat` & `ChatCode`. At `pos2048`, Adaptive MTP with `thr=2.0` reaches `59.10 GPU / 57.90 Wall tok/s` — see Stage 10.)*

### Key Stage 5 Kernel Ablations (Pre-`q35_mpp`)

- **1-Barrier SIMD FWHT + Free `grp_sum_x` (`NOSX`):** Each 32-thread SIMD group owns exactly 128 elements (one `g128` group) at the end of `fwht_block_f16` and emits its exact sum via `simd_sum`. Downstream `gemv_2bit_g128_q35` and `lm_head` eliminate all `sx` accumulation — pushing the 248k `lm_head` (`338 MB`) to **`1.20 ms` (`281 GB/s` = `97.3%` of raw DRAM ceiling)**.
- **Zero-Branch Specialized `gemv_2bit_g128_q35_m{1,2,3,4}`:** Splitting `M=1..4` into dedicated kernels with a single accumulator `half4 h[MT]` for `M ≥ 2` eliminated severe register spilling at `M=4`:

  | Target Forward (`27B`, 64L + `248k lm_head`) | Before | After | Scaling vs `M=1` |
  | --- | ---: | ---: | ---: |
  | `M=1` (Decode) | 31.05 ms | **30.61 ms** | `1.00×` |
  | `M=2` (MTP `K=1` verify) | 36.38 ms | **33.50 ms** | **`1.09×`** |
  | `M=3` (MTP `K=2` verify) | 49.33 ms | **40.76 ms** | **`1.33×`** |
  | `M=4` (MTP `K=3` verify) | 146.06 ms | **60.06 ms** (`2.43×` faster) | `1.96×` |
  | `TTFT` (28 prompt tok) | 772.5 ms | **344.0 ms** (`2.25×` faster) | — |

- **Zero-Copy `O(1)` GDN Rollback:** `gdn_conv_silu_q35` and `gdn_recurrent_norm_q35` operate on a slot-indexed `(K+2)`-slot state pool. Committing any accepted prefix `0..K` is a **single integer index swap** — zero bytes copied across the 151 MB FP32 SSM state.
- **Single-Pass Multi-Token `lm_head` + `gemv_q4_g32_q35_m2`:** `lm_head_m{2,3,4}_argmax_q35` verifies all `M` tokens in one pass over the 338 MB vocabulary matrix, and `gemv_q4_g32_q35_m2` reuses the 265 MB MTP Q4 weights across `M=2` catch-up pairs.
- **Exact Greedy Parity Verification:** **12 / 12 EXACT bit-for-bit** across `Apollo`, `Chat`, and `ChatCode` for `K=1`, `K=2`, and `Adaptive K∈{1,2}` (`thr=2.0` & `3.0`). *(Note: earlier Stage 5 `K=3` tests showed a single `0.001` FP16 logit tie flip at `Chat@75` between `(466: 19.171) ' or'` and `(303: 19.170) ' in'`.)*

---

### Stage 6–7 Optimizations (Async CB, `g128 NOSX`, OTF MPP Prefill, Split-KV, Adaptive MTP)

- **Async Command-Buffer Pipelining (`--async-depth N`, default `4`):** Sliding-window ring buffer overlaps GPU execution with CPU submission, collapsing the `waitUntilCompleted` bubble from `340–420 µs` to **`~10 µs`** across all models (`6/6 EXACT` parity vs `--async-depth 1`).
- **`g128 NOSX` + Zero-Branch `gemv_2bit_g128_m1_nosx` (`ternary_llm`):** Producers (`rmsnorm_m1_g128`, `fused_add_rmsnorm_m1_g128`, `ffn_act_mul_m1_g128`, `fused_qknorm_rope_kv_gqa_m1_g128`) emit exact group-128 activation sums; `SG=2, LR=4` hits **`204–249 GB/s`** (`151k lm_head`: **`276.2 GB/s`**), jumping `Bonsai-1.7B` `358.9 → 401.3`, `4B` `161.1 → 198.5`, `8B` `106.0 → 114.8 tok/s`.
- **On-the-Fly `2bit_g128 → threadgroup half → Metal 4.x MPP matmul2d` (`q35_mpp.metal` / `kernels_mpp.metal`):** Unpacks `2-bit g128` directly into a `16 KB` `threadgroup` tensor with zero duplicate Layout B allocation — shrinking **`Bonsai-8B` GPU RAM `5.60 → 2.02 GB`**, load time `1.13 → 0.43 s`, and cutting `27B` `TTFT(34)` `442.6 → 205.4 ms` (`pp128`: `383.5 tok/s`).
- **Split-KV Flash-Decoding (`pos >= 256`):** 8-split `gqa_split_kv_m1_stage1` + `reduce` (`mode=0/1/2` supporting standard, `g128_nosx`, and BitNet SubLN) speeds up `pos=1024` attention **`2.78–3.95×`** (`BitNet-2B`: **`40.0 → 10.3 µs`, `254 GB/s`**; `Bonsai-8B`: **`49.5 → 17.8 µs`, `236 GB/s`**; `2000 tok`: **`114.4 → 39.0 µs`, `2.93×`**). On `bonsai2_llm` `hd=256` this is extended to 16-way batched `M=1..4` Split-KV (see Stage 8–10 additions).
- **Adaptive MTP `K ∈ {1, 2}` (`--draft-k 0`) & FP32 Rejection Sampling (`--temp > 0`):** Zero-extra-DRAM `lm_head_m1_top2_q35` computes exact top-2 logit margin `best1 - best2` to pick `K=1` vs `K=2` per round (**`12/12 EXACT` short-prompt parity**, Stage 10 `32/32` long-context parity; beats both fixed `K=1` and `K=2` on `Chat` **`51.5/50.4`** and `ChatCode` **`57.5/56.3 tok/s`**, and reaches **`59.10/57.90 tok/s`** at `pos2048`), while `--temp 0.7 --top-p 0.9` achieves **`88.2%` accept (`48.3/46.7 tok/s`)** via exact speculative resampling.

## Quick Start

### Requirements & Compatibility

- **Tested:** Apple M5 Pro (20 GPU cores, 48 GB Unified Memory), macOS 27.2.1, Xcode command-line tools (`cmake`, `xcrun`).
- **Metal 4.x MPP tensor ops** (`mpp::tensor_ops::matmul2d` in `shaders/kernels_mpp.metal` and `shaders/qwen35_mpp.metal`) require **macOS 26+** (`MTLLanguageVersion4_0`; `kernels_mpp.metal` selects `4.1` on macOS 27+) and an **Apple M5-family GPU** (M5 / M5 Pro / M5 Max / M5 Ultra). These shaders compile at **runtime** via `MTLDevice` (`newLibraryWithSource:`); the offline `metal` toolchain is optional.
- **Fallback:** On older macOS or non-M5 GPUs the engine still runs via Metal 3.1 kernels (`kernels.metal`, `qwen35_ops.metal`) and scalar `m1..m4` GEMV prefill (`bonsai2_llm`; 2-bit prefill in `ternary_llm`) with a clear stderr warning; Metal 4.x MPP prefill is disabled and prefill throughput is substantially lower.
- **Note:** `qwen35_mpp.metal` currently compiles as **Metal 4.0** while `kernels_mpp.metal` uses **Metal 4.1 on macOS 27+** (`4.0` on macOS 26); both are grouped as **Metal 4.x MPP** in this README.

### 1. Build & Run Verification Suites

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/ternary_bench --verify-only   # 265 / 265 PASS (140 block-160 + 125 per-channel)
./build/ternary_block_bench           # 14 / 14 PASS (cold-DRAM ring layer benchmarks)
```

### 2. Convert & Run Live Models

```bash
# LOCT v1: BitNet-b1.58-2B-4T / Falcon-E-1B-Instruct
python3 scripts/convert_bitnet.py   --model-dir <hf-snapshot> --out models/bitnet-2b-4t.loct
python3 scripts/convert_falcon_e.py --model-dir <hf-snapshot> --out models/falcon-e-1b.loct
./build/ternary_llm --model models/bitnet-2b-4t.loct --lm-head q4 --decode-mode base243 --async-depth 4 --prompt-ids "128000,791,6864,315,9822,374" --max-new 64
python3 scripts/run_bitnet.py --model models/bitnet-2b-4t.loct --prompt "The capital of France is" --max-new 48

# LOCT v2: Ternary-Bonsai 1.7B / 4B / 8B (Qwen3, group-128, OTF MPP)
python3 scripts/convert_bonsai.py --model-dir <hf-snapshot> --out models/ternary-bonsai-8b.loct
python3 scripts/run_bitnet.py --model models/ternary-bonsai-8b.loct --tokenizer-dir <hf-snapshot> --prompt "..." --chat --chat-format qwen

# BQ35 + BM2: Ternary-Bonsai 2-4B & 2.5-27B (+ Adaptive MTP v2, --draft-k 0 = K∈{1,2})
python3 scripts/convert_bonsai2.py     --model-dir <hf-snapshot> --out models/bonsai-2.5-27b.bq35
python3 scripts/convert_bonsai2_mtp.py --mtp-file <hf-snapshot>/mtp/mtp-v2-head.safetensors --out models/bonsai-2.5-27b-mtp.bm2
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 --draft-k 0 --adapt-thresh 2.0 --prompt-ids "760,6511,314,9338,369" --max-new 64
```

### 3. Stage 8–10 CLI Flags: Chunked Prefill, W8A8 Audit, Server, Prefix Snapshots & SpecDec

```bash
# Chunked prefill (default auto C=512 for M>512 multiples of 256; --prefill-chunk 0 disables)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 64 --prefill-chunk 512

# Force FP16 OTF MPP prefill (audit / verification fallback; default is OTF W8A8)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 8 --prefill-fp16

# Audit-only raw FP32 final-token logits dump (V*4 bytes; incompatible with --mtp/--serve/--save-prefix)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 1 --dump-logits /tmp/logits.f32

# Prefix-state snapshot / restore (v2 B2PFX002 with FNV-1a64 model fingerprint; no --mtp)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314" --max-new 1 --save-prefix /tmp/prefix.b2pfx
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 64 --load-prefix /tmp/prefix.b2pfx

# Hardened OpenAI-compatible SSE server (loopback-only 127.0.0.1; greedy temp=0)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --serve 8080 --max-seq 8192 --max-new 64
# GET /health, GET /v1/models, POST /v1/chat/completions (stream:true SSE or stream:false)

# 1.7B -> 8B cross-model speculative decoding (LOCT v2 Qwen3 models, shared tokenizer)
./build/ternary_llm --model models/ternary-bonsai-8b.loct --draft-model models/ternary-bonsai-1.7b.loct --spec-k 2 --max-new 64 --max-seq 1024
```

> The W8A8 quality audit helper `scripts/audit_w8a8_quality.py` (Python stdlib only) runs `build/bonsai2_llm` sequentially in default W8A8 and `--prefill-fp16` modes against a pre-tokenized prompt JSON, using `--dump-logits` for final-token logit metrics and default greedy 32-token runs; the prompt set used for the audit above lives in the gitignored `.research/` vault (not part of a release checkout). `--serve` is single-threaded sequential greedy; `messages` fall back to deterministic byte→token-id mapping (`1000+byte`) since the C++ server embeds no Hugging Face tokenizer.

<details>
<summary><b>Sample Outputs</b></summary>

**`BitNet-b1.58-2B-4T` (`324.2 GPU / 323.5 wall tok/s`, `--lm-head q4 --decode-mode base243 --async-depth 4`):**
```text
> The capital of France is Paris. Paris is a city in France, and it is known for its beautiful architecture, delicious food, and rich history. It is also a popular destination for tourists from all over the world.
```

**`Ternary-Bonsai-2.5-27B` (`51.5–57.5 GPU tok/s` short prompt with Adaptive MTP v2 `K∈{1,2}`):**
```text
> In 1969, Apollo 11 astronauts landed on the Moon. In 1970, Apollo 13 was a "successful failure" that returned safely. In 1971, Apollo 15 was the first lunar landing with a lunar rover. In 1972, Apollo 16 and 17 were the...
```

</details>

---

## Benchmark on Your Mac (`M5 / M5 Pro / M5 Max / M5 Ultra`)

```bash
./scripts/bench_my_mac.sh
```

A **one-command, zero-dependency** reproducible benchmark for community Apple Silicon owners (macOS default bash 3.2+ and standard macOS tools only — no Python or pip packages required at runtime). It:

- Auto-detects chip, GPU cores, unified memory, and macOS version; mirrors the Stage 10 daemon suites and uses the same deterministic prompt formula `ids[i] = ((i*1103515245 + 12345) % 50000) + 100`.
- Checks for required `models/bonsai-2.5-27b.bq35` + `models/bonsai-2.5-27b-mtp.bm2` and prints exact convert commands (see Quick Start) if missing; builds a Release binary automatically if `build/bonsai2_llm` (and `build/ternary_llm` when optional models exist) is missing.
- Runs `pp512`, `pp2048`, `pp4096` (`max-new 8`), `pos2048` Base (`max-new 32`), `pos2048` Adaptive MTP (`--draft-k 0`, `max-new 32`), and optionally `1.7B→8B` SpecDec `K=2` (`--max-new 64`) if both `models/ternary-bonsai-8b.loct` and `models/ternary-bonsai-1.7b.loct` exist.
- Prints progress, host diagnostics, and the table header to **stderr**; **stdout is exactly one copy-pasteable Markdown table row**. Writes full raw JSON (host, repo rev, commands, per-run metrics/status, derived `prefill_tok_s`, peak RSS, row) to **`/tmp/ternary_bench_result.json`** (`schema: ternary_bench_my_mac_v1`; override with `BENCH_MY_MAC_JSON=...`, timeout with `BENCH_MY_MAC_TIMEOUT`, default 900 s per run). Throughput in `tok/s`; memory/peak RSS in GB = GiB (`2^30` bytes).

| Chip | GPU Cores | Unified Memory | macOS | pp512 (tok/s) | pp2048 (tok/s) | pp4096 (tok/s) | pos2048 Base GPU/Wall (tok/s) | pos2048 Adaptive MTP GPU/Wall (tok/s) | 1.7B->8B SpecDec-k2 GPU/Wall (tok/s) | Peak RSS (GB) | Notes |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Apple M5 Pro | 20 | 48 GB | 27.2.1 | 673.4 | 646.9 | 606.8 | 31.1 / 31.1 | 58.9 / 57.8 | 126.7 / 122.4 | 7.63 | all ok |

*Smoke-test sample row from the reference Apple M5 Pro (exit code 0, JSON valid, `7.628 GB` peak RSS) — within thermal/run-to-run variance of the Stage 10 baselines (`pp512 671–682`, `pp2048 ~646`, `pp4096 ~605`, `pos2048` Base `~31.3/31.2`, Adaptive MTP `~59.1/57.9`, SpecDec `~126.8/122.8 tok/s`).*

---

## Kernel Roofline & Microbenchmarks

All kernel benchmarks use **cold-DRAM ring timing** (`≥ 280 MB` distinct buffers), cached `MPSMatrixMultiplication` (FP16) references, and batched Metal GPU timestamps (`GPUStartTime`/`GPUEndTime`).

![DualTernaryLinear Sweep — Throughput and Effective Bandwidth vs M](plots/dual_ternary_sweep.png)

![Decode Speedup vs 2-bit GEMV](plots/decode_speedup_vs_2bit.png)

<details>
<summary><b>DualTernaryLinear: Exact Block-160 vs <code>MPSMatrixMultiplication</code> (FP16)</b></summary>

| Shape (`N×K`) | Cold `M*` | `M=1` `2-bit` | `M=1` `base243_lut` | `M=1` `MPS FP16` | `M=16` `int4_mpp` | `M=32` `int4_mpp` | `M=32` `MPS FP16` | `M=1024` `int4_mpp` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | `16` | 68.4 µs (234 GB/s) | **64.2 µs (196 GB/s)** | 428.8 µs | **380.9 µs** | 439.0 µs (8.6 TF/s) | **437.2 µs (8.6 TF/s)** | 7.37 ms (16.3 TF/s) | **4.06 ms (29.6 TF/s)** |
| `14336×4096` | `16` | **61.6 µs (281 GB/s)** | 65.0 µs (196 GB/s) | 413.3 µs | **298.4 µs** | **322.2 µs (11.7 TF/s)** | 473.3 µs (7.9 TF/s) | 6.93 ms (17.4 TF/s) | **3.77 ms (31.9 TF/s)** |
| `5120×17408` | `16` | 100.2 µs (240 GB/s) | **96.8 µs (197 GB/s)** | 659.9 µs | **510.1 µs** | **508.9 µs (11.2 TF/s)** | 695.4 µs (8.2 TF/s) | 11.86 ms (15.4 TF/s) | **7.08 ms (25.8 TF/s)** |

- **Footprint (`ProductionMinimal`, `Base-243` + `int4_mpp` + scales):** `42.76 MB (5.83 bpw)` for `4096×14336`, `43.24 MB (5.89 bpw)` for `14336×4096`, `64.74 MB (5.81 bpw)` for `5120×17408`.

</details>

<details>
<summary><b>DualTernaryLinear: Per-Channel BitNet b1.58 MPP (Dynamic INT8 <code>X</code> Quantization Included)</b></summary>

| Shape (`N×K`) | `M=64` `w4a8` (`4.0 bpw`) | `M=64` `MPS FP16` | `M=128` `w4a8` | `M=128` `MPS FP16` | `M=512` `w8a8` | `M=512` `MPS FP16` | `M=1024` `w8a8` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | **240.3 µs (31.3 TOP/s)** | 526.9 µs | **377.7 µs (39.8 TOP/s)** | 597.3 µs | **1.15 ms (52.2 TOP/s)** | 1.96 ms | **2.22 ms (54.2 TOP/s)** | 4.06 ms |
| `14336×4096` | **192.1 µs (39.1 TOP/s)** | 500.4 µs | **315.2 µs (47.7 TOP/s)** | 562.3 µs | **1.01 ms (59.7 TOP/s)** | 1.88 ms | **2.02 ms (59.6 TOP/s)** | 3.77 ms |
| `5120×17408` | **368.8 µs (30.9 TOP/s)** | 822.7 µs | **579.3 µs (39.4 TOP/s)** | 935.2 µs | **1.64 ms (55.5 TOP/s)** | 3.01 ms | **3.43 ms (53.2 TOP/s)** | 7.08 ms |

`gemm_w4a8_mpp_perch` beats `MPS FP16` by **2.2×–2.6× at `M=64`**, and `gemm_w8a8_mpp_perch` hits **53–60 TOP/s end-to-end** (**1.8×–2.1× faster than `MPS FP16`** at `M=512..1024`).

</details>

<details>
<summary><b>BitNet-b1.58-2B-4T Optimization Progression (<code>150 → 328 tok/s</code>) & FP16 Overflow Fix</b></summary>

| Stage / Configuration | Active Weights + `lm_head` | Decode (GPU / Wall) | Key Change |
| --- | ---: | ---: | --- |
| `fp16` `lm_head` + `2-bit` | 1.63 + 0.66 GB | 6.65 ms (**150.3 tok/s**) | Initial live runner |
| `q8` `lm_head` + `base243` | 1.52 + 0.33 GB | 5.24–5.36 ms (**186.6–190.8 tok/s**) | Quantized `lm_head` + Base-243 |
| `q4` `lm_head` + `base243` (blk-160) | 1.52 + 0.16 GB | 4.68–4.78 ms (**209.0–213.7 tok/s**) | 4-bit `lm_head` |
| `q4` `lm_head` + `2-bit` (Stage 2) | 1.60 + 0.16 GB | 3.78 / 4.18 ms (**264.3 / 239.5 tok/s**) | Per-channel SWAR GEMV |
| `q4` `lm_head` + `2-bit` (Stage 3) | 1.60 + 0.16 GB | 3.49 / 3.83 ms (**286.9 / 260.9 tok/s**) | `nosx` + SubLN fold into `proj_o` |
| **`q4` `lm_head` + `base243` (Stage 3)** | **1.49 + 0.16 GB** | **3.05 / 3.41 ms (328.1 / 293.2 tok/s)** | **2 KB `half4[256]` LUT (`PIPE=true`) + 512T `ffn_act_subnorm_m1` + `lm_head nosx` (281–287 GB/s)** |

- **Why naive FP16 overflows on `BitNet-2B-4T`:** `relu(gate)² * up` reaches `8.29 × 10⁹` in Layer 0 and residual streams hit `132,167` (> FP16 max `65,504`). Solved with zero extra memory via FP32 max-abs scaling inside `ffn_act_subnorm_f16` and `0.125×` (`2⁻³`) residual scaling (exploiting `RMSNorm` scale invariance, `eps' = eps / 64`).
- **Stage 4 ablations:** `half4[256]` LUT (`2.01 ms`) beat table-free `TQ1_0` (`q *= 3`, `2.75 ms`); `PIPE=false` saved `−204 µs` on `gemv_2bit_g128` (`2.29 → 2.09 ms`); `MTLIndirectCommandBuffer` (`--icb`, 64/64 exact parity) proved the `~330 µs` `wall − GPU` gap is Metal's `commit`/`waitUntilCompleted` round-trip, not CPU dispatch encoding.

</details>

<details>
<summary><b>Cold-DRAM Transformer Block Ring (<code>ternary_block_bench</code>, Latest Regression)</b></summary>

- **14 / 14 PASS** vs CPU FP32 reference (`nrmse = 0.00048–0.00187` FP16/BF16-exact paths; `0.01251–0.02011` `W4A8`/`W8A8` paths).
- **`BitNet-b1.58-2B-4T`** (`30L`, `54.20 MB/L`): `123.2 µs/L` (`M=1`, `pos=128`) · `2,437.5 µs/L` (`M=512` fused, **7,001.8 tok/s**).
- **`Llama-3-8B Ternary`** (`32L`, `267.80 MB/L`, `W8A8` perch): **`221.6 µs/L`** (`M=1`, `pos=128`, **141.0 tok/s**) · `1,545.1 µs/L` (`M=128`, **2,588.9 tok/s**) · `2,510.9 µs/L` (`M=256`, **3,186.1 tok/s**).

</details>

---

## Repository Layout

```text
CMakeLists.txt
include/ternary/
  packer.hpp               # Base-243, 2-bit, INT4/INT8 tile packers
  dual_linear.hpp          # DualTernaryLinear (ProductionMinimal / BenchmarkAll)
  transformer_block.hpp    # Zero-allocation single-encoder transformer block
src/
  packer.cpp               # Deterministic packing & layout preparation
  dual_linear.mm           # Metal buffer management, MPS ref, cold-ring calibration
  transformer_block.mm     # Block encoding & 2-layer fused residual pipeline
  llm_main.mm              # ternary_llm (LOCT v1/v2, Q4/Q8/FP16 lm_head, --icb, --draft-model/--spec-k cross-model SpecDec)
  bonsai2_main.mm          # bonsai2_llm (BQ350001 Qwen3.5 GDN+FullAttn+FWHT+MTP, chunked prefill, OTF W8A8, --serve SSE, --save/--load-prefix B2PFX002)
  bonsai2_mtp.hpp          # BM2MTP01 Q4 g32 draft head loader/encoder + tail-only MTP prefill
  bench_main.cpp           # 265-test verifier & M=1..1024 sweep
  block_bench_main.cpp     # 14-test block verifier & cold-ring layer bench
shaders/
  kernels.metal            # Base-243 half4 LUT, SWAR 2-bit, g128, Metal 3.1 GEMMs, SpecDec verify
  kernels_mpp.metal        # Metal 4.x mpp::tensor_ops INT4/INT8/W4A8/W8A8 GEMMs (4.1 on macOS 27+, 4.0 on 26)
  block_ops.metal          # RMSNorm, RoPE, GQA, SubLN, Q4/g128 lm_head, ICB kernels, SpecDec verify
  qwen35_ops.metal         # 1-barrier FWHT+NOSX, m1..m4 GEMV, top-2 margin, GDN pool, tiled FullAttn, batched 16-way Split-KV, Q4 MTP
  qwen35_mpp.metal         # Metal 4.0 OTF 2bit_g128 -> threadgroup half (FP16 MPP) / int8 (W8A8 MPP) -> matmul2d
scripts/
  convert_bitnet.py        # BitNet-b1.58-2B-4T -> .loct
  convert_falcon_e.py      # Falcon-E-1B-Instruct -> .loct
  convert_bonsai.py        # Ternary-Bonsai 1.7B/4B/8B -> LOCT v2 .loct
  convert_bonsai2.py       # Ternary-Bonsai 2/2.5 -> .bq35
  convert_bonsai2_mtp.py   # MTP v2 safetensors -> .bm2
  run_bitnet.py            # Tokenizer/chat CLI wrapper (--chat-format bitnet|qwen)
  bench_my_mac.sh          # Zero-dependency community benchmark row (Stage 10 suite)
  audit_w8a8_quality.py    # Stdlib W8A8 vs --prefill-fp16 logit & greedy quality audit
  bench_mlx_stage9.py      # Official MLX comparison harness (--tag stage10)
  bench_daemon.py          # Single-GPU interleaved A/B benchmark daemon
  plot.py                  # Kernel sweep & speedup plots
  plot_ladder.py           # Hero scaling ladder & Stage 10 27B plot
  plot_vs_baselines.py     # Earlier short-prompt head-to-head plot
  plot_mlx_stage10.py      # Stage 10 Ours vs Official MLX chart
  test_prefix_cache.sh     # B2PFX002 prefix snapshot parity & TTFT reuse test
  test_sse_server.sh       # OpenAI-compatible SSE server + prefix reuse test
  test_serve_hardening.sh  # Server HTTP/SSE hardening + snapshot fingerprint test
  test_sse_overlap.sh      # Pipelined SSE decode parity & timing test
  test_longctx_8k_stage10.sh   # 8K chunked parity, peak RSS & long-context test
  test_agentic_sse_stage10.sh  # 4K shared-prefix multi-turn agentic SSE test
plots/
  scaling_ladder_m5pro.png
  mlx_stage10_m5pro.png
  vs_mlx_llamacpp_m5pro.png
  dual_ternary_sweep.png
  decode_speedup_vs_2bit.png
```

---

## Honest Trade-offs & Next Steps

- **W8A8 prefill is approximate numerical equivalence, not bit-identical to FP16:** final-token logit NRMSE `0.48–3.27%`, max-abs `0.09–1.45`, cosine `0.99947–0.99999`; top-1 agrees `10/10`, top-5 sets `8/10`, and 32-token greedy matches `8/10` (`261/320`) across the 10-prompt audit. The two greedy divergences occur at generated token index 2 (`math_reasoning`, `long_4096_outlier_mix`). Activation-outlier-prone long prompts show the largest logit deltas (`long_2048_outlier_mix` NRMSE `3.27%`, max-abs `1.454`), yet its greedy 32-token rollout matched exactly; `long_4096` had smaller logit deltas (`1.59%`) but diverged greedily early. Use `--prefill-fp16` when strict FP16-prefill behavior is required (measured `~1.39–1.42×` slower on `pp512/pp2048/pp4096`).
- **Official MLX benchmark caveat:** `mlx_vlm 0.7.4` applies `lm_head` over the full prefill hidden sequence instead of last-token only, which inflates MLX prefill TTFT and allocator peak (`23.547 GB` peak vs `8.839 GB` active); MLX runs single-pass prefill while ours runs chunked `C=512` + W8A8 MPP; ours TTFT is GPU command-buffer time while MLX TTFT is synced wall time, and MLX exposes no separate GPU timer. Stage 10 numbers are measured as-is for the official runtime; if a future `mlx_vlm` slices logits to the last token, the prefill and memory comparison should be re-benchmarked. MLX loads faster (`0.496 / 0.620 s` + `0.441 s` processor build vs our `1.400 / 1.460 s`), while our max RSS is lower (`8.325` vs `9.721 GB`).
- **Hardware requirement:** Metal 4.x MPP tensor ops require **macOS 26+** and an **Apple M5-family GPU** (tested on M5 Pro, macOS 27.2.1). On older macOS or non-M5 GPUs, the engine falls back to Metal 3.1 kernels + scalar `m1..m4` GEMV prefill with a clear stderr warning and substantially lower prefill throughput. `qwen35_mpp.metal` currently compiles as Metal 4.0 while `kernels_mpp.metal` selects 4.1 on macOS 27+.
- **Exact block-160 MPP scaling overhead:** At `M=128..1024`, block-160 `gemm_int4_mpp` (`15.4–17.4 TF/s`) trails `MPS FP16` (`25.8–31.9 TF/s`) because per-160 scales inside the `K` loop need a second `cooperative_tensor<float>`. Per-channel `W4A8`/`W8A8` recovers full Neural Accelerator throughput (**53–60 TOP/s**).
- **Metal 3.1 vs 4.x compute ceiling:** `simdgroup_matrix<half,8,8> → float` caps at `7.63 TF/s` on M5 Pro, while Metal 4.x `mpp::tensor_ops::matmul2d` unlocks `31.6 TF/s` (FP16/INT4) and `60+ TOP/s` (INT8).
- **Remaining realistic items:** reduce W8A8 logit deltas on outlier-prone 2K/4K prompts (e.g. outlier-aware/calibrated activation scaling) without giving up the `1.4–1.9×` prefill gain; the `--serve` loop is single-threaded sequential greedy with deterministic byte→token-id `messages` fallback (no embedded tokenizer) and `--mtp` loaded but unused by the server path, so real tokenizer integration and concurrent request handling remain future work; cross-model SpecDec currently targets the shared-tokenizer `1.7B→8B` Qwen3 LOCT v2 pair, and `K=3/4` were slower than `K=2`; long-context prefill scales ~`2.24×` in time for 2× tokens from `4K → 8K` due to intra-chunk FullAttn growth.
