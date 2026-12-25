<div align="center">

# Ternary Metal Engine

**Zero-framework C++20 + Metal 3.1 / 4.x MPP engine for ternary LLMs (`1B → 27B`) on Apple Silicon — up to `423 tok/s`, 27B B=8 decode `79–104 tok/s` wall (`80–105` GPU), and `1.14×–3.48×` vs official Apple MLX.**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-0F766E.svg?style=flat-square)](#build)
[![Metal](https://img.shields.io/badge/Metal-3.1%20%2B%204.x%20MPP-0284C7.svg?style=flat-square)](#architecture)
[![Apple Silicon](https://img.shields.io/badge/Hardware-Apple%20M5%20Pro%20(48%20GB)-1E293B.svg?style=flat-square)](#requirements)
[![Verification](https://img.shields.io/badge/Tests-279%20PASS-16A34A.svg?style=flat-square)](#verification--quality-gates)
[![Dependencies](https://img.shields.io/badge/Runtime-Zero%20External%20Deps-D97706.svg?style=flat-square)](#architecture)

</div>

## Release Closure — 27B vs Official Apple MLX

Same **Apple M5 Pro (20 GPU cores, 48 GB unified memory, measured 289.30 GB/s DRAM ceiling)**, deterministic token-id prompts (`((i*1103515245+12345)%50000)+100`), greedy `temp=0`, 64 generated tokens per measurement, official `mlx-vlm 0.7.4` + PrismML bundled runtime (`mlx 0.32.3`, `mlx_lm 0.31.3`, Python 3.12.7). All GPU processes were serialized under an exclusive `/tmp/m5_gpu.lock`; configs were interleaved in rotated order with thermal cooldowns.

### Official `mlx_vlm` baseline (single stream, 64 generated tokens)

| P | Mode | Prefill tok/s | TTFT ms | Decode tok/s | Peak RSS GiB | Alloc peak GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | Base | 441.75 [441.25–442.25] | 1159.0 [1157.7–1160.3] | 29.83 [29.75–29.92] | 8.783 | 9.654 |
| 512 | MTP bs3 (K=2) | 452.23 [452.23–452.24] | 1132.2 [1132.2–1132.2] | 34.59 [32.86–36.31] | 9.048 | 9.894 |
| 2048 | Base | 448.22 [447.81–448.63] | 4569.2 [4565.0–4573.4] | 29.35 [29.34–29.35] | 8.783 | 12.004 |
| 2048 | MTP bs3 (K=2) | 450.78 [450.68–450.87] | 4543.3 [4542.3–4544.2] | 43.38 [43.13–43.64] | 9.060 | 12.244 |
| 4096 | Base | 440.39 [439.75–441.03] | 9300.9 [9287.3–9314.5] | 28.75 [28.74–28.75] | 8.791 | 15.053 |
| 4096 | MTP bs3 (K=2) | 441.84 [441.20–442.47] | 9270.4 [9257.2–9283.7] | 40.85 [40.77–40.94] | 9.047 | 15.293 |
| 8192 | Base | 423.81 [420.94–426.68] | 19330.2 [19199.4–19461.1] | 27.65 [27.62–27.69] | 8.783 | 21.690 |
| 8192 | MTP bs3 (K=2) | 421.99 [421.44–422.54] | 19412.8 [19387.4–19438.3] | 34.23 [34.20–34.26] | 9.047 | 21.969 |

### B=1 plain / Adaptive MTP vs `mlx_vlm` (wall tok/s; GPU in brackets)

| Model | P | Ours prefill tok/s | Ours plain | MLX base | Ratio | Ours +MTP | MLX MTP | Ratio | MTP accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1 default) | 512 | 915.76 | 33.90 [33.90] | 29.83 | 1.14× | 49.60 [51.15] | 34.59 | 1.43× | 71.4 [71.4–71.4] |
| BQ350001 (v1 default) | 2048 | 938.21 | 33.55 [33.60] | 29.35 | 1.14× | 59.65 [61.45] | 43.38 | 1.37× | 100.0 [100.0–100.0] |
| BQ350001 (v1 default) | 8192 | 890.95 | 31.80 [31.90] | 27.65 | 1.15× | 52.25 [53.70] | 34.23 | 1.53× | 93.2 [93.2–93.2] |
| BQ350002 (v2 Base-243) | 512 | 749.36 | 38.40 [38.50] | 29.83 | 1.29× | 51.10 [52.80] | 34.59 | 1.48× | 71.4 [71.4–71.4] |
| BQ350002 (v2 Base-243) | 2048 | 952.82 | 37.80 [37.90] | 29.35 | 1.29× | 61.35 [63.40] | 43.38 | 1.41× | 100.0 [100.0–100.0] |
| BQ350002 (v2 Base-243) | 8192 | 905.01 | 35.70 [35.75] | 27.65 | 1.29× | 55.10 [56.70] | 34.23 | 1.61× | 95.5 [95.5–95.5] |

### B=4 + Batched MTP K=1 (default auto-gate ON) vs `mlx_vlm`

| Model | P | Ours aggregate GPU tok/s | Ours aggregate wall tok/s | Per-slot wall | MLX base | Ratio | MTP accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1 default) | 512 | 87.38 [87.19–87.57] | 86.84 [86.66–87.02] | 21.71 | 29.83 | 2.91× | 77.5 [77.5–77.5] |
| BQ350001 (v1 default) | 2048 | 80.07 [79.50–80.64] | 78.75 [78.20–79.30] | 19.69 | 29.35 | 2.68× | 58.2 [58.2–58.2] |
| BQ350001 (v1 default) | 8192 | 69.65 [69.56–69.73] | 68.64 [68.57–68.71] | 17.16 | 27.65 | 2.48× | 55.6 [55.6–55.6] |
| BQ350002 (v2 Base-243) | 512 | 79.70 [79.59–79.81] | 79.15 [79.00–79.30] | 19.79 | 29.83 | 2.65× | 77.5 [77.5–77.5] |
| BQ350002 (v2 Base-243) | 2048 | 72.06 [72.00–72.13] | 70.93 [70.87–70.98] | 17.73 | 29.35 | 2.42× | 58.2 [58.2–58.2] |
| BQ350002 (v2 Base-243) | 8192 | 63.67 [63.58–63.77] | 62.80 [62.70–62.89] | 15.70 | 27.65 | 2.27× | 55.6 [55.6–55.6] |

### B=8 narrow `int2b_format` MPP batched decode vs `mlx_vlm`

| Model | P | Ours aggregate GPU tok/s | Ours aggregate wall tok/s | Per-slot wall | MLX base | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1 default) | 512 | 105.46 [104.56–106.36] | 103.91 [103.04–104.78] | 12.99 | 29.83 | 3.48× |
| BQ350001 (v1 default) | 2048 | 102.16 [101.87–102.44] | 100.71 [100.43–100.98] | 12.59 | 29.35 | 3.43× |
| BQ350001 (v1 default) | 4096 | 97.45 [97.45–97.45] | 96.14 [96.14–96.14] | 12.02 | 28.75 | 3.34× |
| BQ350001 (v1 default) | 8192 | 87.96 [87.96–87.96] | 86.88 [86.88–86.88] | 10.86 | 27.65 | 3.14× |
| BQ350002 (v2 Base-243) | 512 | 95.21 [95.02–95.40] | 93.87 [93.66–94.08] | 11.73 | 29.83 | 3.15× |
| BQ350002 (v2 Base-243) | 2048 | 91.39 [91.21–91.58] | 90.16 [89.96–90.35] | 11.27 | 29.35 | 3.07× |
| BQ350002 (v2 Base-243) | 4096 | 87.11 [87.11–87.11] | 85.98 [85.98–85.98] | 10.75 | 28.75 | 2.99× |
| BQ350002 (v2 Base-243) | 8192 | 80.35 [80.35–80.35] | 79.39 [79.39–79.39] | 9.92 | 27.65 | 2.87× |

### Peak RSS across regimes (`/usr/bin/time -l` max RSS, GiB)

| Regime | v1 | v2 | MLX |
| --- | ---: | ---: | ---: |
| B=1 plain / +MTP | 7.23 / 8.07 | 6.12 / 6.95 | 8.79 / 9.06 |
| B=4 +MTP default | 9.61 | 8.44 | — |
| B=8 narrow MPP | 10.15 | 8.98 | — |

### Serve concurrency highlight — 4×16K and 8×8K live HTTP requests

| Case | Model | Slots | Max seq | Prompt len | Gen tok | Wall s | Total tok/s (prompt+gen) | Gen tok/s | Peak RSS GiB | max_b / slots | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| v2:4x16K | v2 | 4 | 16384 | 16352 | 16 | 108.6 | 603.1 | 0.59 | 11.238 | 4/4 | ok |
| v2:8x8K | v2 | 8 | 8192 | 8160 | 16 | 102.3 | 639.3 | 1.25 | 12.264 | 8/8 | ok |

Launch flags: `--mtp ... --batch-decode --batch-mtp --slots N --prefix-pool N --prefix-pool-mb 2048 --serve 8080 --max-seq 16384|8192 --max-new 64` (v2 Base-243 model). MLX `mlx_vlm` is single-stream only and cannot serve concurrent slots; its single-stream decode is the aggregate baseline in the tables above.

Methodology: fresh process per measurement, greedy `temp=0`, 64 generated tokens, deterministic token ids; ours B=4/B=8 use `--batch-spec --prefill-chunk 512` and report `BATCH_STATS` aggregate decode tok/s (prefill excluded from decode tok/s; prefill/TTFT reported separately for B=1 and MLX). MLX baseline uses `mlx_vlm 0.7.4` + bundled runtime with internal warmup, EOS disabled, `draft_block_size=3` (K=2), and applies lm_head over the full prefill sequence (official runtime caveat, measured as-is). Full per-run ranges and definitions: `.research/FINAL_BENCH_VS_MLX.md`.

Reproduce with `python3 scripts/bench_vs_mlx_final.py`; raw JSON: `.research/FINAL_BENCH_VS_MLX.json`.

## Release Closure highlights

- **`exp_172` fixed (root cause documented in `.research/exp_172_root_cause.md`):** the intermittent mixed-length batched-MTP parity flip was a pre-existing cross-threadgroup read/write race on the GDN conv carryover pool in prefill (`gdn_conv_silu_par_q35`: the `m0=0` block read `conv_pool` while the last block wrote the same slot inside one dispatch). Fix: only the `m0=0` block writes the new carryover after reading the old one. Post-fix stress: **100/100 fresh-process parity** (`v1`/`v2` × `B=3`/`B=4`; 20 runs with `BONSAI_POISON_BUFFERS=1` NaN-poisoned work buffers/KV cache) + **5/5 `MTL_SHADER_VALIDATION=1` clean runs**.
- **B=4 Batched MTP is now default-ON at every position** (`BONSAI2_BATCH_MTP_B`/`MINPOS_*` env overrides still take precedence): Wave-8 M=8 narrow-MPP verify gives `1.05–1.35×` over plain B=4 and `2.27–2.91×` over single-stream MLX base (`~63–87 tok/s` aggregate at 512–8192; see tables above). B=2 default-on at all positions; B=3 remains at `pos >= 8192`.
- **B=8 narrow `int2b_format` MPP decode:** `Metal 4.1` `mpp::tensor_ops::matmul2d` with `int2b_format` threadgroup-packed weights (BM=8, BN=32, BK=128, NSG=2, FP32 per-group epilogue; 1 KB v1 / 512 B v2 code LUTs; zero weight duplication); **`~87–104 tok/s` wall aggregate at 512–8192** on v1 and **`~79–94 tok/s`** on v2 (`2.87–3.48×` vs single-stream MLX base; `--batch-exact-scalar` restores the literal Wave-7 scalar path).
- **v2 `BQ350002` Base-243 format** is the opt-in 1.75-bpw single-layout format (5 trits/byte, 5.94 GB on disk): higher decode/prefill/memory efficiency than v1 `BQ350001` (7.20 GB) on compatible sequences, exact greedy parity, converted locally with `./build/bq35_to_v2` (v1 remains the default shipped format; `--prefill-fp16` is v1-only).
- **Quality & isolation:** narrow-MPP quality audit vs FP32 exact reference: **NRMSE mean `0.0208%` (v1) / `0.0207%` (v2)**, max-abs `4.8e-4`, top-1 `80/80` rows (`10/10` prompts); greedy agreement **128/128 = 100%** on the Wave-8 audit prompts, `8/8` slots exact; slot invariance **100% bit-exact** (B=4/B=8, short/long/mixed peers, v1+v2); NIAH **8/8** at B=8 + **4/4** at B=4 batched MTP (v1+v2, zero cross-slot bleed); batched-MTP self-consistency B=2..4 exact.
- **Final A/B token parity:** B=1 Base vs Adaptive MTP exact `64/64` at every measured position; B=4/B=8 slot-0 outputs match MLX base `64/64` at every position. At `P=2048` the scalar B=1 path differs from MLX/B=4/B=8 by one deterministic near-tie token at generated index 58 (`248045` vs `248046`, `58/64` prefix, same for v1/v2 base/+MTP); this is arithmetic-path near-tie, not a race, and is consistent with the ~0.021% NRMSE audit.
- **Full safety suite re-run after fix:** `unit_gates 279 PASS`, 12/12 v1/v2 parity suites, exact-scalar parity, batched-MTP parity + live serve, Wave-8 batched suite (slot invariance, NIAH, MTP self-consistency, shader validation), narrow-MPP agreement, quality audits, 8-slot serve (`--model both --max-seq 8192`), tools, multi-slot pool, and swarm E2E all PASS.

## Architecture

```mermaid
flowchart LR
    W["Logical ternary W ∈ {-1, 0, +1}"]
    W -->|"LOCT v1 (dual-layout)"| A1["Layout A: Base-243 (1.7 bpw)<br/>Layout B: W4A8/W8A8 MPP"]
    W -->|"LOCT v2 / BQ35"| A2["2bit_g128 (2.125 bpw)<br/>or BQ350002 Base-243 (1.75 bpw)<br/>single-layout + OTF unpack → MPP"]
    A1 --> E1["ternary_llm (LOCT v1)<br/>Falcon-E-1B · BitNet-2B-4T"]
    A2 --> E2["ternary_llm (LOCT v2)<br/>Bonsai 1.7B / 4B / 8B + cross-model SpecDec"]
    A2 --> E3["bonsai2_llm (BQ35 + BM2MTP01)<br/>Bonsai 2-4B · 2.5-27B + MTP v2<br/>B=1..8 hybrid scheduler + serve pool"]
```

- **27B model (`BQ35`):** 64 layers (48 GDN linear-attention + 16 FullAttn), `D=5120`, `Dff=17408`, `nh=24`, `nkv=4`, `hd=256`, `rotary_dim=64`, `vocab=248320`, Hadamard block `1024`. Single-layout weights only — no Layout B duplication.
  - v1 `BQ350001`: 2-bit ternary `g128` + FP16 scale (`2.125 bpw` incl. scale), 7.20 GB on disk.
  - v2 `BQ350002`: Base-243 5-trits/byte (`1.75 bpw` incl. 2-byte code LUT + FP16 scale per 128 weights), 5.94 GB; same dense/norm/sign sections, converted with `bq35_to_v2`.
  - MTP head `BM2MTP01`: Q4 affine `group_size=32` (~5 bpw, 266 MB) sharing target embedding/lm_head; v2 MTP head loaded from the PrismML `mtp-v2-head.safetensors` sidecar.
- **Prefill:** OTF ternary → INT8 W8A8 (`mpp::tensor_ops::matmul2d`) at `M >= 8` with per-row weights and dynamic per-token X quantization; chunked prefill (default auto chunk `1024` for `M > 1024` multiples of 256; `--prefill-chunk 512` common, `0` disables) with seamless GDN conv/SSM carryover; MPP tiled causal FlashAttention (`BQ=16`, `BK=128`); fused RMSNorm+FWHT+quant, fused SwiGLU+FWHT+quant, GDN prefill conv/recurrence kernels. `--prefill-fp16` forces FP16 OTF MPP tiles for v1; v2 requires the W8A8 path.
- **Decode — B=1:** pipelined M=1 decode; Adaptive MTP `K∈{1,2}` (`--draft-k 0`, threshold 2.0) with shared-KV Split-KV head-group attention (`mh1` exact arithmetic for verify) and **`O(1)` zero-copy GDN rollback** (slot-indexed conv/SSM pool + integer pointer swap; no state copies).
- **Decode — batched B=2..8 (`src/batch_decode.hpp`):** hybrid scheduler; 1 active slot uses solo (base or MTP), 2..8 active slots run one batched `M=B` weight pass per token step. `M=2..7` use exact scalar GEMV/MTP-verify kernels (bit-identical per-row arithmetic to M=1); `M=8` uses the **Metal 4.1 narrow `int2b_format` MPP path** (`shaders/qwen35_mpp_narrow.metal`): `BM=8, BN=32, BK=128, NSG=2`, 1 KB TG weight tile, half×int2b→FP32 cooperative accumulator, FP32 per-g128 scale epilogue, v1 SWAR→int2b LUT (1 KB) / v2 Base-243→int2b code LUT (512 B). `--batch-exact-scalar` / `BONSAI2_BATCH_EXACT_SCALAR=1` restores the literal scalar M=2..8 path.
- **Batched K=1 MTP (`--batch-mtp`, B=2..4):** target pair-verify `M=2B` (2 causal rows per slot; paired conv snapshot + per-slot GDN recurrence; exact per-row `mh1` Split-KV attention for short/long mixed rows), batched MTP draft pass (Q4 multi-row) and batched lm_head argmax. Default auto-gate: **B=2 ON all positions; B=4 ON all positions (M=8 narrow-MPP verify); B=3 ON at `pos >= 8192`**; overrides: `BONSAI2_BATCH_MTP_B`, `BONSAI2_BATCH_MTP_MINPOS_B2/B3/B4`, `BONSAI2_BATCH_MTP_MINPOS`.
- **Prefill GDN conv fix (`exp_172`):** `gdn_conv_silu_par_q35` now lets only the `m0=0` threadgroup touch the carryover pool (read old carry first, write new last-3-token carry after), eliminating a cross-threadgroup read/write race that could corrupt small prompts (e.g., len 23) and flip near-tie greedy tokens. Deterministic debug replay: `BONSAI_SIMULATE_CONV_RACE=1 BONSAI_SIM_RACE_LAYER=8 BONSAI_SIM_RACE_SLOT=0` on `lcg(23,1)` reproduces the pre-fix `...488,2908,3766` signature; regression poison: `BONSAI_POISON_BUFFERS=1`.
- **Prefill / decode fidelity:** W8A8 OTF prefill is approximate vs FP16 (details in collapsed audit below); exact-parity decode/MTP paths are token-exact vs base. Narrow-MPP M=8 weights use exact ternary trits + FP32 per-group epilogue; quality audit vs FP32 exact reference is NRMSE ~`0.021%` with 100% greedy agreement.
- **Serving (`--serve`, `--slots 1..8`, `--prefix-pool`):** loopback-only OpenAI-compatible HTTP/SSE server; decoupled non-blocking socket I/O thread; hybrid scheduler per slot; in-RAM LRU forkable prefix snapshots (KV + GDN conv/SSM + MTP head state, format-tagged with FNV model fingerprint); `--tokenizer <tokenizer.json>` zero-dep Qwen ChatML/BPE + OpenAI `tools`/`tool_calls`; `--batch-decode --batch-mtp` enables default B=4 MTP in serve (server batched-MTP verify uses the exact scalar M=8 GEMV per row so greedy parity is independent of dynamic batch-size/arrival order; CLI `--batch-spec` B=4 MTP keeps the narrow-MPP verify path), B=8 plain batched uses the narrow MPP path. Verified 8-slot concurrent NIAH/parity and 4×16K / 8×8K concurrency stress (`603.9` / `639.8` total tok/s incl. prefill, peak RSS `11.24` / `12.26 GiB`, `max_b=4/4` and `8/8`).

## Verification & quality gates

| Gate | Result | Artifact |
| --- | --- | --- |
| `unit_gates` (`ternary_bench --verify-only` + `ternary_block_bench`) | **279 PASS** (265 verify + 14 block) | `.research/rel_logs/unit_gates_*.log` |
| 12-suite parity v1 + v2 vs cached CLI tokens | **12/12 PASS** each | `.research/rel_logs/parity_v*_12.log` |
| `exp_172` fresh-process stress (v1/v2 × B=3/B=4) | **100/100 PASS** (20 poison) + **5/5 validation clean** | `.research/exp172_stress.log`, `.research/exp_172_root_cause.md` |
| Slot-invariance (B=4/B=8, short/long/mixed peers, v1+v2) | **100% exact** | `.research/rel_logs/wave8_batched_all_both.log` |
| NIAH 8/8 B=8 + 4/4 B=4 batched-MTP, v1+v2 | **PASS**, zero cross-slot bleed | same |
| Batched-MTP self-consistency B=2..4 (mixed/near-tie/join-leave) + default auto-gate | **PASS** | `.research/rel_logs/wave8_batched_all_both.log` |
| Quality audit vs `--batch-exact-scalar` / FP32 exact | v1 **128/128 = 100%** greedy exact, 8/8 slots; NRMSE mean **0.0208%** max 0.0216%; v2 mean **0.0207%** max 0.0211%; maxAbs **4.8e-4**, top-1 **80/80** rows (10/10) | `.research/rel_logs/quality_batch_v*.log` |
| Serve 8 slots `--model both --max-seq 8192` (parity, NIAH 8/8, RSS) | **PASS** (RSS ~10–11 GiB) | `.research/rel_logs/serve_slots8_both.log` |
| Serve tools / multi-slot pool / local swarm E2E | **PASS** | `.research/rel_logs/serve_tools.log`, `serve_multislot.log`, `swarm_e2e_all.log` |
| Final interleaved MLX A/B (both models, B=1/B=4/B=8, RSS, 4×16K/8×8K serve) | see tables above / `.research/FINAL_BENCH_VS_MLX.md` | `.research/FINAL_BENCH_VS_MLX.json` |

## Quick Start

### Requirements

- Apple Silicon (`arm64`) and macOS. Metal 4.x MPP tensor ops (`kernels_mpp.metal`, `qwen35_mpp.metal`) require **macOS 26+**; the Metal 4.1 narrow `int2b_format` M=8 decode path in `qwen35_mpp_narrow.metal` requires **macOS 27+ / Metal 4.1** on an Apple M5-family GPU and falls back to exact scalar M=8 GEMV if unavailable. Older/non-M5 Macs fall back to Metal 3.1 kernels/scalar prefill with a clear stderr warning and lower throughput.
- Tested: Apple M5 Pro (20 GPU cores, 48 GB unified memory), macOS 27.2.1, Xcode command-line tools (`cmake`, `xcrun`).
- Zero external runtime dependencies in the C++/Metal engine (Python stdlib only for helper/tests; conversion scripts need numpy/safetensors on the converter host; MLX comparison needs the official MLX env).

### Build & Verify

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
# or just: ./scripts/quiet_build.sh   (prints BUILD_OK)

./build/ternary_bench --verify-only      # 265 verification checks PASS (140 block-160 + 125 per-channel)
./build/ternary_block_bench              # 14 block verification checks PASS
```

### Convert Models

```bash
# BQ35 v1 (default BQ350001) + BM2 MTP head
python3 scripts/convert_bonsai2.py     --model-dir <hf-snapshot> --out models/bonsai-2.5-27b.bq35
python3 scripts/convert_bonsai2_mtp.py --mtp-file <hf-snapshot>/mtp/mtp-v2-head.safetensors \
  --out models/bonsai-2.5-27b-mtp.bm2

# Optional v2 BQ350002 Base-243 (1.75 bpw; CPU-only converter, no re-download)
./build/bq35_to_v2 models/bonsai-2.5-27b.bq35 models/bonsai-2.5-27b-v2.bq35

# Other formats: LOCT v1 BitNet/Falcon, LOCT v2 Bonsai 1.7B/4B/8B
python3 scripts/convert_bitnet.py   --model-dir <hf-snapshot> --out models/bitnet-2b-4t.loct
python3 scripts/convert_bonsai.py   --model-dir <hf-snapshot> --out models/ternary-bonsai-8b.loct
```

### Run Decode & MTP

```bash
# 27B B=1 plain (v1 default; substitute models/bonsai-2.5-27b-v2.bq35 for Base-243 v2)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 \
  --prompt-ids "760,6511,314,9338,369" --max-new 64 --max-seq 1024 --temp 0

# B=1 Adaptive MTP K∈{1,2} (--draft-k 0; --draft-k 1/2 pins K)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 --draft-k 0 \
  --prompt-ids "760,6511,314,9338,369" --max-new 64 --max-seq 1024 --temp 0

# B=4 K=1 Batched MTP — default auto-gate ON (no env override; spec file: "<ids> <max_new> <join> <leave>")
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --batch-spec batch4.txt --batch-slots 4 --max-seq 4096 --prefill-chunk 512 --temp 0 \
  --draft-k 1 --batch-mtp

# B=8 plain batched decode via default Metal 4.1 narrow int2b_format MPP path
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 \
  --batch-spec batch8.txt --batch-slots 8 --max-seq 8192 --prefill-chunk 512 --temp 0
# literal Wave-7 scalar fallback: add --batch-exact-scalar (or BONSAI2_BATCH_EXACT_SCALAR=1)
```

### Serve (OpenAI-compatible SSE, multi-slot, prefix pool, MTP)

```bash
TOKENIZER=$(ls ~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B-mlx-2bit/snapshots/*/tokenizer.json | head -1)

# 4-slot hybrid server with batched K=1 MTP default (B=4 auto-gate ON) + forkable prefix pool
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 --tokenizer "$TOKENIZER" \
  --batch-decode --batch-mtp --slots 4 --prefix-pool 4 --prefix-pool-mb 2048 \
  --serve 8080 --max-seq 16384 --max-new 512

# 8-slot server (5..8 active slots use plain batched decode; 8 active rows use narrow MPP M=8)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 --tokenizer "$TOKENIZER" \
  --batch-decode --batch-mtp --slots 8 --prefix-pool 4 --prefix-pool-mb 2048 \
  --serve 8080 --max-seq 8192 --max-new 512

# v2 Base-243 opt-in: replace --model with models/bonsai-2.5-27b-v2.bq35
# Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream true/false; tools/tool_calls)
```

Other CLI flags:
- `--prefill-chunk 0` disables chunking; `--prefill-chunk 512` forces 512-token chunks; `--prefill-fp16` forces FP16 OTF prefill (v1 only).
- `--save-prefix prefix.b2pfx` / `--load-prefix prefix.b2pfx` — fingerprinted prefix snapshots (B2PFX002, no `--mtp`).
- `--batch-slots N` (`N<=8`), `--batch-mtp`, `--draft-k 0..3`, `--temp 0`.
- Batch-MTP env overrides: `BONSAI2_BATCH_MTP_B="2,3,4"` (explicit mask), `BONSAI2_BATCH_MTP_MINPOS_B4=0`, `BONSAI2_BATCH_MTP_MINPOS=8192`; precedence explicit B list > per-B minpos > global minpos > auto table.
- Regression/debug: `BONSAI_POISON_BUFFERS=1` (allocation-time NaN poison of scratch buffers + K_cache); `BONSAI_SIMULATE_CONV_RACE=1` + `BONSAI_SIM_RACE_LAYER=<i>` + `BONSAI_SIM_RACE_SLOT=<s>` (deterministic replay of the pre-fix prefill conv race; off by default).
- Tests: `scripts/test_wave8_batched.py all --model both`, `scripts/test_batch_mtp.py parity --v1 --v2`, `scripts/test_batch_mtp.py serve --v2`, `scripts/test_serve_slots8.py --model both --max-seq 8192`, `scripts/test_swarm_e2e.py all`, `scripts/bench_vs_mlx_final.py`.

## Scaling Ladder (`1B → 27B`)

![Apple M5 Pro Ternary Scaling Ladder & 27B Performance](plots/scaling_ladder_m5pro.png)

| Model | Engine & Architecture | Active Weights + `lm_head` | Disk | Load | Decode (GPU / Wall) | Prefill | FP32 Ref Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`tiiuae/Falcon-E-1B-Instruct`** | `ternary_llm` · 24L Llama · `base243` + `q4` (`d=4`) | 1.14 + 0.03 GB | 1.86 GB | 1.97 s | **423.6 / 422.6 tok/s** | **5,641–6,649 tok/s** | `16430 (' Paris')` |
| **`prism-ml/Ternary-Bonsai-1.7B`** | `ternary_llm` · 28L Qwen3 · `g128 NOSX` (`d=8`) | **0.37 + 0.08 GB** | 457 MB | **0.18 s** | **401.3 / 399.0 tok/s** | **6,293 tok/s** (`20.3 ms`) | `12095 (' Paris')` |
| **`microsoft/BitNet-b1.58-2B-4T`** | `ternary_llm` · 30L ReLU² + SubLN · `base243` + `q4` (`d=4`) | 1.49 + 0.16 GB | 2.60 GB | 3.07 s | **324.2 / 323.5 tok/s*** | `5,050 tok/s` (`pp1024`) | `2.314 vs 2.329` (0.6%) |
| **`prism-ml/Ternary-Bonsai-4B`** | `ternary_llm` · 36L Qwen3 · `g128 NOSX` (`d=4`) | **0.97 + 0.10 GB** | 1.07 GB | **0.22 s** | **198.5 / 198.1 tok/s** | **2,297 tok/s** (`55.7 ms`) | `12095 (' Paris')` |
| **`prism-ml/Ternary-Bonsai-2-4B`** | `bonsai2_llm` · 24 GDN + 8 Attn · `had=512` (`d=4`) | 0.95 + 0.17 GB | 1.13 GB | **0.21 s** | **151.6 / 151.4 tok/s** | **1,952 tok/s** (`65.6 ms`) | Top-5 exact (`11751: 13.281`) |
| **`prism-ml/Ternary-Bonsai-8B`** | `ternary_llm` · 36L Qwen3 · `g128 NOSX` (`d=4`) | **1.85 + 0.17 GB** | 2.18 GB | **0.43 s** | **114.8 / 114.7 tok/s** | **1,362 tok/s** (`94 ms`) | `12095 (' Paris')` |
| **`Ternary-Bonsai-8B` + `1.7B→8B` SpecDec `K=2`** | `ternary_llm` · 36L target + 28L draft | 1.85 + 0.17 GB (+ 1.7B draft) | 2.18 GB (+ 457 MB draft) | — | **126.8 / 122.8 tok/s** | — | **64/64 EXACT** |
| **`prism-ml/Ternary-Bonsai-2.5-27B`** | `bonsai2_llm` · 48 GDN + 16 Attn · `had=1024` (`q35_mpp`) | 6.46 + 0.34 GB | 7.20 GB | **1.26 s** | **32.8 / 32.7 tok/s** | **383.5 tok/s** (`334 ms`) | `11751 (' Paris', 16.187)` |
| **`Ternary-Bonsai-2.5-27B + MTP v2`** | + Q4 `g32` draft head (`adaptive K∈{1,2}`, zero-copy GDN) | +0.27 GB | +266 MB | 1.39 s | **51.5–57.5 / 50.4–56.3 tok/s** | `TTFT(34): 217.5 ms` (+MTP) | **12 / 12 EXACT** |

*\*At `pos=1024` with Split-KV Flash-Decoding, `BitNet-2B-4T` sustains **`230.7 / 226.3 tok/s`** and `Bonsai-8B` sustains **`102.1 / 101.8 tok/s`** (`+1.08 ms` over `pos=0`).* See `.research/` reports for full Wave-7/Wave-8 tables.

## Benchmark on Your Mac (`M5 / M5 Pro / M5 Max / M5 Ultra`)

```bash
./scripts/bench_my_mac.sh
```

One-command, zero-dependency benchmark (macOS bash 3.2+, standard tools; standard Python not required). Auto-detects chip/GPU cores/memory/macOS; builds Release `-j4` if binaries are missing; checks `models/bonsai-2.5-27b.bq35` + `models/bonsai-2.5-27b-mtp.bm2`; runs `pp512/pp2048/pp4096`, `pos2048` Base + Adaptive MTP, and optional `1.7B→8B` SpecDec `K=2`. **stdout:** one Markdown row; **JSON:** `${TMPDIR:-/tmp}/ternary_bench_result.json` (overrides `BENCH_MY_MAC_JSON`, `BENCH_MY_MAC_TIMEOUT`).

| Chip | GPU Cores | Unified Memory | macOS | pp512 (tok/s) | pp2048 (tok/s) | pp4096 (tok/s) | pos2048 Base GPU/Wall (tok/s) | pos2048 Adaptive MTP GPU/Wall (tok/s) | 1.7B->8B SpecDec-k2 GPU/Wall (tok/s) | Peak RSS (GB) | Notes |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Apple M5 Pro | 20 | 48 GB | 27.2.1 | 673.4 | 646.9 | 606.8 | 31.1 / 31.1 | 58.9 / 57.8 | 126.7 / 122.4 | 7.63 | all ok |

<details>
<summary><b>W8A8 prefill fidelity audit (approximate vs FP16)</b></summary>

Default OTF W8A8 prefill is approximate vs `--prefill-fp16`: across 10 diverse prompts (203–4096 tokens), final-token logit **NRMSE 0.48–3.27%**, max-abs 0.09–1.45, cosine 0.99947–0.99999, top-1 10/10, top-5 8/10, 32-token greedy exact 8/10 (261/320; divergences at token 2 on `math_reasoning` and `long_4096_outlier_mix`). `--prefill-fp16` forces FP16 OTF MPP (~480/467/435 tok/s at pp512/2K/4K vs ~675/649/606 default; 1.39–1.42× slower). v2 `BQ350002` has no `--prefill-fp16` path. Detailed audit: `.research/` (`scripts/audit_w8a8_quality.py`).

</details>

<details>
<summary><b>vs llama.cpp / short-prompt MLX coverage (LOCT models)</b></summary>

Short prompts (`64–96` generated tokens), same Apple M5 Pro (48 GB), greedy `temp=0`: `mlx-lm 0.31.3` for 1.7B/4B/8B, `mlx-vlm` + PrismML runtime for 2-4B/2.5-27B.

| Model | Prompt / Mode | Official MLX (`tok/s` / Load) | Ours: GPU / Wall (`tok/s` / Load) | **Ours / MLX** |
| --- | --- | ---: | ---: | ---: |
| **`Ternary-Bonsai-1.7B`** | Base (`64 tok`) | `338.7` / `0.35 s` | **401.3 / 399.0** / **`0.18 s`** | **`1.18×`** |
| **`Ternary-Bonsai-4B`** | Base (`64 tok`) | `171.9` / `0.39 s` | **198.5 / 198.1** / **`0.22 s`** | **`1.15×`** |
| **`Ternary-Bonsai-8B`** | Base (`64 tok`) | `105.0` / `0.48 s` | **114.8 / 114.7** / **`0.43 s`** | **`1.09×`** |
| **`Ternary-Bonsai-2-4B`** | Base (`64 tok`, `had=512`) | `117.8` / `1.15 s` | **151.6 / 151.4** / **`0.21 s`** | **`1.29×`** |
| **`Ternary-Bonsai-2.5-27B`** | `Apollo` Base (`64 tok`) | `29.8` / `1.35 s` | **32.8 / 32.8** / **`1.26 s`** | **`1.10×`** |

`llama.cpp` Metal on `Falcon-E-1B-Instruct`: `Q4_K_M` 196.2 tok/s / `Q2_K` 257.0 tok/s vs our `ternary_llm` `423.6/422.6` (`2.15×` / `1.64×`, prefill `5,641–6,649` vs `4,019–4,086 tok/s`).

</details>

<details>
<summary><b>Kernel roofline & microbenchmarks</b></summary>

- Cold-DRAM ring timing (`>=280 MB` distinct buffers) on Apple M5 Pro: Metal 3.1 `simdgroup_matrix<half,8,8>` caps ~7.63 TF/s; Metal 4.x `mpp::tensor_ops::matmul2d` reaches 31.6 TF/s FP16/INT4 and 60+ TOP/s INT8.
- `2bit_g128` lm_head (248k vocab, 338 MB) at `1.20 ms` = `281 GB/s` (97.3% of measured DRAM ceiling); Wave-8 M=8 narrow MPP reduces 27B backbone decode projection cost to ~63–69 ms v1 / ~72–77 ms v2 per step; remaining tail (lm_head ~5 TOP/s issue floor, GDN state traffic ~302 MB/slot/step, FullAttn Split-KV ~7.4 ms @ 8K, norm/FWHT ~1.8 ms) is at physical floors (exp_171).
- The `BQ35` single-layout OTF unpack keeps threadgroup tiles `<=32 KB` (16 KB half/int8 tiles) with zero duplicated weight storage.

</details>

## Repository Layout

```text
CMakeLists.txt
include/ternary/           # packers, dual-linear, transformer block headers
src/
  bonsai2_main.mm          # bonsai2_llm: BQ35 v1/v2, MTP, chunked W8A8/FP16 prefill,
                           #   batched B=2..8 + narrow MPP M=8, batched MTP, --serve pool
  batch_decode.hpp         # hybrid multi-slot scheduler (prefill chunks + solo/batch decode)
  bonsai2_mtp.hpp          # BM2MTP01 Q4 g32 draft head + tail-only MTP prefill
  convert_bq35_v2.cpp      # bq35_to_v2: BQ350001 -> BQ350002 Base-243 converter
  llm_main.mm              # ternary_llm (LOCT v1/v2, SpecDec, lm_head modes)
  bench_main.cpp / block_bench_main.cpp  # 279 verification checks
  packer.cpp / dual_linear.mm / transformer_block.mm
shaders/
  qwen35_ops.metal         # FWHT/NOSX, GDN (pool/conv/rec), tiled/Split-KV attention,
                           #   M=1..8 GEMV, Q4 MTP, paired batched-MTP attention/conv
  qwen35_mpp.metal         # Metal 4.0 OTF ternary -> TG FP16/INT8 tiles -> matmul2d
  qwen35_mpp_narrow.metal  # Metal 4.1 int2b_format narrow M=8 decode (BM8 BN32 BK128 NSG2)
  kernels.metal / kernels_mpp.metal / block_ops.metal   # LOCT v1/v2 engines
scripts/
  convert_bonsai2.py / convert_bonsai2_mtp.py / convert_bonsai.py / convert_bitnet.py
  (v2 conversion: build/bq35_to_v2 from src/convert_bq35_v2.cpp)
  bench_vs_mlx_final.py    # Final Release Closure interleaved MLX A/B + RSS + serve concurrency
  bench_vs_mlx_wave6.py    # prior Wave-6 MLX harness (kept for reference)
  bench_my_mac.sh          # one-command community benchmark row
  test_wave8_batched.py    # slot invariance / NIAH / batched-MTP / shader validation suite
  test_batch_mtp.py        # batched-MTP parity / NIAH / validate / bench / live serve
  test_batched_decode.py   # parity / NIAH / stepbench / 12-suite v2 parity harness
  test_serve_slots8.py / test_serve_multislot.py / test_serve_tools.sh / test_serve_hardening.sh
  test_swarm_e2e.py        # live 4-slot swarm + v2 smoke E2E
  audit_wave8_quality.py / audit_w8a8_quality.py
  bench_daemon.py / bench_submit.py / bench_mcp.py  # single-GPU lock-aware benchmark daemon
  plot*.py / microbench_m48_mma.mm / test_w8_narrow_m8.py
models/                    # (gitignored) BQ35 v1/v2 + BM2 MTP + LOCT models
```

<details>
<summary><b>Detailed Wave-8 / release source reports</b></summary>

- `.research/FINAL_BENCH_VS_MLX.md` — final Release Closure interleaved MLX A/B (B=1/B=4/B=8, v1/v2, RSS, 4×16K/8×8K serve).
- `.research/exp_172_root_cause.md` — root cause, deterministic replay, fix, 100/100 stress + validation.
- `.research/serve_batch_mtp_parity_fix.md` — dynamic serve batch-size mixing / solo scratch GDN export fix.
- `.research/wave8_mma_report.md` — Wave-8 Step 0 microbenchmark, narrow MPP, batched MTP, quality/gate artifacts.
- `.research/wave7_100tps_report.md` — Wave-7 B=1..8 scaling, exact parity fixes, serve pool.
- `.research/exp_*` — experiment cards, dead ends (`.research/DEAD_ENDS.md`).

</details>
