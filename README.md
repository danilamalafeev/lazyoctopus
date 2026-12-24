<div align="center">

# Ternary Metal Engine

**Zero-framework C++20 + Metal 3.1 / 4.x MPP engine for ternary LLMs (`1B → 27B`) on Apple Silicon — up to `423 tok/s`, `671 tok/s` 27B prefill, and `1.29–1.90×` vs official Apple MLX.**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-0F766E.svg?style=flat-square)](CMakeLists.txt)
[![Metal](https://img.shields.io/badge/Metal-3.1%20%2B%204.x%20MPP-0284C7.svg?style=flat-square)](shaders/)
[![Apple Silicon](https://img.shields.io/badge/Hardware-Apple%20M5%20Pro%20(48%20GB)-1E293B.svg?style=flat-square)](#requirements--compatibility)
[![Verification](https://img.shields.io/badge/Tests-265%20%2B%2014%20PASS-16A34A.svg?style=flat-square)](#quick-start--benchmark-on-your-mac)
[![Dependencies](https://img.shields.io/badge/Runtime-Zero%20External%20Deps-D97706.svg?style=flat-square)](#key-techniques)

</div>

![Ternary-Bonsai-2.5-27B: Ours vs Official Apple MLX on Apple M5 Pro](plots/mlx_stage10_m5pro.png)

## 27B vs Official Apple MLX

Same **Apple M5 Pro (20 GPU cores, 48 GB)**, deterministic token-id prompts (`((i*1103515245+12345)%50000)+100`), greedy `temp=0`, official `mlx-vlm 0.7.4` + PrismML bundled runtime (`mlx 0.32.3`, `mlx_lm 0.31.3`, Python 3.12.7). **10/10 sweep with exact greedy parity** (prefill `8/8`, decode `32/32`, ours Base vs Adaptive MTP `32/32`).

| Workload / Metric | Ours | Official Apple MLX | Ours / MLX |
| --- | ---: | ---: | ---: |
| `pp512` prefill (`max-new 8`) | **671.30 tok/s** | 435.51 tok/s | **`1.54×`** |
| `pp2048` prefill | **646.37 tok/s** | 441.88 tok/s | **`1.46×`** |
| `pp4096` prefill | **605.58 tok/s** | 432.05 tok/s | **`1.40×`** |
| `pp8192` prefill | **536.98 tok/s** | 415.66 tok/s | **`1.29×`** |
| `pos2048` Base decode | 31.30 GPU / 31.20 Wall tok/s | 28.91 tok/s | `1.083×` / `1.079×` |
| `pos2048` **Adaptive MTP `K∈{1,2}`** | **59.10 GPU / 57.90 Wall tok/s** | 40.65 tok/s (bs3, `K=2`) | **`1.454×`** / **`1.424×`** |
| `pos4096` Base decode | 30.40 GPU / 30.30 Wall tok/s | 28.37 tok/s | `1.072×` / `1.068×` |
| `pos4096` **Adaptive MTP `K∈{1,2}`** | **54.40 GPU / 53.40 Wall tok/s** | 35.94 tok/s (bs3, `K=2`) | **`1.514×`** / **`1.486×`** |
| `pos8192` Base decode | 28.60 GPU / 28.60 Wall tok/s | 27.15 tok/s | `1.053×` / `1.053×` |
| `pos8192` **Adaptive MTP `K∈{1,2}`** | **50.10 GPU / 49.20 Wall tok/s** | 26.36 tok/s (bs3, `K=2`) | **`1.901×`** / **`1.867×`** |
| Max RSS (`/usr/bin/time -l`) | **8.325 GB** | 9.721 GB (peak 23.547, active 8.839) | lower RSS |

**`1.29×–1.54×` faster prefill (512–8K), `1.45×–1.90×` faster long-context Adaptive MTP (2K–8K)**; Base decode `1.053×–1.083×` GPU / `1.053×–1.079×` Wall. Adaptive MTP acceptance: `21/21` (100.0%) at 2K, `20/21` (95.2%) at 4K, `20/22` (90.9%) at 8K (`2.82 / 2.58 / 2.58` tok/round; `--draft-k 0`, threshold `2.0`). MLX best block `bs3/K=2` plotted; MLX `bs2`: `30.23 / 29.12 / 23.25 tok/s`.

### Methodology & Caveats

- **Official MLX caveat:** `mlx_vlm 0.7.4` applies `lm_head` over the **full prefill hidden sequence** instead of last-token only; our engine computes last-token `lm_head` only. MLX is measured **as-is**, inflating its prefill TTFT and allocator peak (`23.547 GB` vs `8.839 GB` active). MLX runs single-pass prefill vs our chunked `C=512` + W8A8, with untimed warmup and EOS disabled so both emit `max_new` tokens; ours TTFT is GPU command-buffer time, MLX TTFT is synced wall time. MLX loads weights faster (`0.496 / 0.620 s` + `0.441 s` build vs `1.400 / 1.460 s`).
- **W8A8 fidelity & fallback:** default OTF INT8 W8A8 prefill vs FP16 across 10 diverse prompts (Python/C++, math, English/Russian, 203–4096 tokens incl. 2K/4K outlier-prone): final-token logit **NRMSE `0.48–3.27%`**, **max-abs `0.09–1.45`**, **cosine `0.99947–0.99999`**, **top-1 `10/10`**, **top-5 sets `8/10`** (overlap ≥4/5), **32-token greedy exact `8/10`** (`261/320`; divergences at generated token 2 on `math_reasoning` and `long_4096_outlier_mix`). Approximate numerical equivalence, **not bit-identical to FP16**; `--prefill-fp16` forces FP16 OTF MPP (`480.3 / 467.2 / 435.4 tok/s` vs `~675 / 649 / 606` on 512/2K/4K, `1.39–1.42×` slower).
- **Hardware requirement:** Metal 4.x MPP tensor ops (`kernels_mpp.metal`, `qwen35_mpp.metal`) require **macOS 26+** (`kernels_mpp.metal` uses 4.1 on macOS 27+, 4.0 on 26; `qwen35_mpp.metal` compiles as 4.0) and an **Apple M5-family GPU** (M5 / M5 Pro / M5 Max / M5 Ultra). Shaders compile at runtime; older macOS/non-M5 GPUs fall back to Metal 3.1 kernels + scalar `m1..m4` GEMV prefill with a clear stderr warning and much lower prefill throughput.

## Model Scaling Ladder (`1B → 27B`)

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

*\*At `pos=1024` with Split-KV Flash-Decoding, `BitNet-2B-4T` sustains **`230.7 / 226.3 tok/s`** and `Bonsai-8B` sustains **`102.1 / 101.8 tok/s`** (`+1.08 ms` over `pos=0`).*

All throughput is **live end-to-end** on **Apple M5 Pro** (20 GPU cores, 48 GB, **289.30 GB/s** measured `bw_read_ceiling`), including embedding, full layer stack, KV/GDN state updates, `lm_head`, and GPU argmax; GPU and wall `tok/s` reported. 27B rows are short prompts; long-context 2K–8K is above. All PrismML Bonsai checkpoints verify strictly symmetric ternary (`max|bias + scale| = 0.000000`). `1.7B→8B` SpecDec `K=2`: `126.8/122.8` vs `113.5/113.3` base (`1.117×/1.084×`; `1.21×/1.17×` vs MLX `105.0`), `66.1%` accept (`37/56`, `2.25 tok/round`), `64/64` exact greedy parity; `K=3/4` slower.

## Quick Start & Benchmark on Your Mac

### Requirements & Compatibility

- **Tested:** Apple M5 Pro (20 GPU cores, 48 GB Unified Memory), macOS 27.2.1, Xcode command-line tools (`cmake`, `xcrun`).
- **Requirements:** Apple Silicon (`arm64`) and macOS; Metal 4.x MPP acceleration additionally requires the macOS 26+ / Apple M5-family setup described in [Hardware requirement](#methodology--caveats) above.

### Build & Verify

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

./build/ternary_bench --verify-only   # 265 / 265 PASS (140 block-160 + 125 per-channel)
./build/ternary_block_bench           # 14 / 14 PASS (cold-DRAM ring layer benchmarks)
```

### Convert & Run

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

### Key CLI Flags

```bash
# Chunked prefill: default auto C=1024 for M>1024 multiples of 256; --prefill-chunk 0 disables
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 64 --prefill-chunk 512

# Force FP16 OTF MPP prefill (verification / fallback; default is OTF W8A8)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 8 --prefill-fp16

# v2 fingerprinted prefix snapshots (B2PFX002 with FNV-1a64 model fingerprint; no --mtp)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314" --max-new 1 --save-prefix /tmp/prefix.b2pfx
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --prompt-ids "760,6511,314,9338,369" --max-new 64 --load-prefix /tmp/prefix.b2pfx

# Hardened OpenAI-compatible SSE server (loopback-only 127.0.0.1; greedy temp=0)
# GET /health, GET /v1/models, POST /v1/chat/completions (stream:true SSE or stream:false)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --serve 8080 --max-seq 8192 --max-new 64

# Serve with speculative MTP decode (--mtp; adaptive K in {1,2} by default in --serve,
# override with --draft-k 0..3; exact greedy parity + prefix reuse with MTP head snapshot)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --serve 8080 --max-seq 8192 --max-new 64

# Optional zero-dep BPE tokenizer for text `messages`/`prompt` requests (Qwen/Bonsai
# tokenizer.json; ChatML template + decoded SSE/JSON text content; no pip deps)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --tokenizer <snapshot>/tokenizer.json --serve 8080 --max-seq 8192 --max-new 64

# OpenAI tools / tool_calls (requires --tokenizer): Qwen3.5 ChatML tools template
# (exact tokenizer_config.json template), `tools` + `tool_choice` (auto|none|named),
# `tool` role + assistant `tool_calls` history, streaming + non-stream tool_calls,
# stop strings, max_completion_tokens, usage.prompt_tokens_details.cached_tokens.
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"bonsai-2.5-27b","stream":true,"max_tokens":128,"enable_thinking":false,
  "messages":[{"role":"user","content":"What is the weather in Paris?"}],
  "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather",
    "parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}]}'

# W6 multi-slot resident pool + forkable in-RAM LRU prefix cache (default `--slots` alone = 4,
# max 8; default `--prefix-pool` = 4 entries, optional `--prefix-pool-mb 2048` byte cap;
# `--prefix-pool 0` disables snapshots; absent flags keep the legacy single-slot path)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --slots 4 --prefix-pool 4 --serve 8080 --max-seq 16384 --max-new 64

# 1.7B -> 8B cross-model speculative decoding (LOCT v2 Qwen3 models, shared tokenizer)
./build/ternary_llm --model models/ternary-bonsai-8b.loct --draft-model models/ternary-bonsai-1.7b.loct --spec-k 2 --max-new 64 --max-seq 1024
```

### Benchmark on Your Mac (`M5 / M5 Pro / M5 Max / M5 Ultra`)

```bash
./scripts/bench_my_mac.sh
```

One-command, zero-dependency benchmark (macOS bash 3.2+, standard tools; no Python/pip). Auto-detects chip/GPU cores/memory/macOS; builds Release `-j4` if binaries are missing; checks required `models/bonsai-2.5-27b.bq35` + `models/bonsai-2.5-27b-mtp.bm2` (prints convert commands if missing); runs `pp512/pp2048/pp4096`, `pos2048` Base + Adaptive MTP, and optional `1.7B→8B` SpecDec `K=2` if models exist. **stdout:** one Markdown row; progress/header on stderr. **JSON:** `/tmp/ternary_bench_result.json` (`ternary_bench_my_mac_v1`; overrides `BENCH_MY_MAC_JSON`, `BENCH_MY_MAC_TIMEOUT`, default 900 s).

| Chip | GPU Cores | Unified Memory | macOS | pp512 (tok/s) | pp2048 (tok/s) | pp4096 (tok/s) | pos2048 Base GPU/Wall (tok/s) | pos2048 Adaptive MTP GPU/Wall (tok/s) | 1.7B->8B SpecDec-k2 GPU/Wall (tok/s) | Peak RSS (GB) | Notes |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Apple M5 Pro | 20 | 48 GB | 27.2.1 | 673.4 | 646.9 | 606.8 | 31.1 / 31.1 | 58.9 / 57.8 | 126.7 / 122.4 | 7.63 | all ok |

*Reference Apple M5 Pro smoke row (exit 0, JSON valid, `7.628 GB` peak RSS).*

## Key Techniques

```mermaid
flowchart LR
    W["Logical Ternary Matrix W ∈ {-1, 0, +1}"]
    W -->|"LOCT v1 (dual-layout)"| A1["Layout A: Base-243 (1.7 bpw)<br/>Layout B: W4A8/W8A8 MPP (5.8 bpw)"]
    W -->|"LOCT v2 / BQ35 (single-layout)"| A2["2bit_g128 (2.1 bpw) ONLY<br/>+ OTF threadgroup half/int8 → MPP"]
    A1 --> E1["ternary_llm (LOCT v1)<br/>Falcon-E-1B · BitNet-2B-4T"]
    A2 --> E2["ternary_llm (LOCT v2)<br/>Bonsai 1.7B / 4B / 8B + cross-model SpecDec"]
    A2 --> E3["bonsai2_llm (BQ35 + BM2MTP)<br/>Bonsai 2-4B · 2.5-27B + MTP v2"]
```

- **Single-layout OTF W8A8 / FP16 MPP:** LOCT v2 and BQ35 store only `2bit_g128` (`2.1 bpw`) and unpack on-the-fly into a `16 KB` `threadgroup` tile (`<= 32 KB` cap) for Metal 4.x `mpp::tensor_ops::matmul2d` — zero duplicate weights. W8A8 is default for `M ≥ 8` (per-row W INT8 scale + dynamic per-row X INT8 quantization); `--prefill-fp16` selects FP16 half tiles. Prefill: **`pp512 671.30`**, **`pp2048 646.37`**, **`pp4096 605.58`**, **`pp8192 536.98 tok/s`**.
- **`C=512` chunked prefill (`--prefill-chunk C`):** global position offset, seamless GDN conv/SSM carryover, per-chunk final norm (`C=1024` default for `M>1024` multiples of 256; `0` disables). Scratchpad buffers shrink **`1001 → 125 MB`**; `pp4096` **`321.6 → 441.6 tok/s`** before W8A8 (`1.37×`); `pp8192` **`15.27 s / 536.7 tok/s`**; peak RSS **`7.09 GB` Base / `7.94 GB` MTP at 8K**; exact parity.
- **16-way batched Split-KV Flash-Decoding `M=1..4`:** shared K/V rows, causal offset, `part [M, nh, 16, 260]`, for long-context decode and Adaptive MTP at `pos ≥ 256` (`long_mtp 53.1 → 59.0 tok/s`, `1.111×`; `2.78–3.95×` attention at `pos=1024` in `ternary_llm`).
- **1-barrier FWHT+NOSX & zero-copy GDN rollback:** each 32-thread SIMD group owns one 128-element `g128` group and emits its exact sum via `simd_sum` — the 248k `lm_head` (`338 MB`) hits **`1.20 ms` (`281 GB/s` = `97.3%` of DRAM ceiling)**. GDN conv/SSM state lives in a slot-indexed `(K+2)` pool; committing any accepted prefix `0..K` is one integer index swap over the 151 MB FP32 SSM state (zero bytes copied).
- **Tail-only MTP prefill:** one `qwen35_attn_kv_prolog` for all K/V rows + tail-pair attention / `o_proj` / FFN, removing the first-verify launch stall: `pos4096` MTP Wall **`49.7 → 53.3 tok/s`** (`+7.2%`, `1.072×`), TTFT **`−1.33 s`** (`14.38 → 13.05 s`), GPU flat, exact parity.
- **Hardened loopback OpenAI-compatible SSE server (`--serve <port>`):** loopback-only `127.0.0.1` enforced, `/health`, `/v1/models`, `/v1/chat/completions` SSE + non-stream, caps (`413`/`431`/`501`), JSON checks, disconnect abort, `stop` / `finish_reason` / `usage` / `X-Prefix-Reused`. A shared 4K prefix gives **`~34×` TTFT reuse** (`213.9` vs `7248 ms`; `214.2` vs `7316.8 ms`), exact parity; pipelined decode (default depth `4`) + async GPU-blit snapshots replace the ~187 MB blocking host memcpy.
- **Serve MTP + zero-dep BPE tokenizer (`--serve --mtp`, `--tokenizer`):** greedy requests use speculative MTP decode (adaptive `K∈{1,2}`, GDN slot rollback, exact greedy parity vs CLI `--mtp --draft-k 0` and base); prefix reuse snapshots the MTP head (KV rows `[0..P-2]` + last hidden) and incrementally prefills the suffix (`32.9×` TTFT reuse at 4K); optional stdlib-only `tokenizer.json` loader (NFC, Qwen regex pretokenizer, ByteLevel BPE, merges, added tokens, ChatML template) decodes SSE/JSON `content` as text while keeping `token_id`/`token_ids`; existing byte-fallback remains default without `--tokenizer`.
- **OpenAI tools / tool_calls (`--serve`, `--tokenizer`):** the Qwen3.5 `tokenizer_config.json` tools ChatML template is rendered exactly (Jinja-compatible sorted/HTML-safe `tojson` tool schemas; system/tools/reasoning instructions, assistant `tool_calls` XML `<function=...>/<parameter=...>` history with JSON-string or object arguments, grouped `<tool_response>` tool results). Requests accept `tools`, `tool_choice` (`auto`/`none`/`required`/named function object with schema validation + filtered prompt), `stop` text strings, `max_tokens`/`max_completion_tokens`, `temperature`/`top_p` (accepted; greedy decode), and `stream`. Model output is parsed for Qwen3.5 XML `<tool_call><function=...><parameter=...>` blocks (multi-call, multi-line C++/Python/shell/unicode arguments, schema-guided parameter typing) plus a `<tool_call>{...}</tool_call>` JSON fallback; raw tags are suppressed from `content`, arguments are validated/emitted as valid JSON, and streaming SSE emits incremental `tool_calls` deltas (`index`/`id`/`type`/`function.name`/`function.arguments` fragments) with `finish_reason: tool_calls`. Non-stream responses return `message.tool_calls` (`content: null` when no preamble) and usage includes `prompt_tokens_details.cached_tokens`; multi-turn assistant tool_calls + tool results extend the cached prefix (`X-Prefix-Reused: 1`). Tools/tool messages require `--tokenizer` (`400` otherwise); `prompt_ids` and byte-fallback paths are unchanged.
- **W6 multi-slot pool + forkable prefix cache + non-blocking HTTP/SSE (`--slots N` default 4 / max 8, `--prefix-pool N` default 4, `--prefix-pool-mb` default 2048 MiB):** each slot owns an independent resident sequence state (16 FullAttn KV caches, GDN conv/SSM slot group, MTP head KV/hidden/token/pos/margin) sharing one read-only weight buffer; per-slot work scratch is reused because the single Metal worker executes one step at a time. A socket I/O thread (`poll` + non-blocking fds) decouples HTTP/1.1 + SSE from the worker; the scheduler binds one slot per quantization round (`step_slot`: prefill slices of <=256 tokens branch-matched to the unsliced `do_ab` MPP threshold, one pipelined M=1 token for base decode, one MTP round for `--mtp`), so streams interleave and a client disconnect cancels + releases its slot within ~1 token quantum. The in-RAM LRU prefix pool stores format-tagged (`BQ350001`/`BQ350002` + FNV fingerprint) GPU-blit prompt snapshots (KV rows + GDN conv/SSM + MTP head state/pos + prompt ids + `next_token`); a primed prefix is forked into any slot via copy-on-fork in ms, exact-match reuse (suffix 0) is ~2–7 ms TTFT vs ~575 ms full 512-token prefill, and hit entries are protected from LRU eviction. `/health` adds `model_id`, `model_format`, `total_slots`/`active_slots`/`free_slots`, `prefix_pool_mode`, `prefix_cache_{size,capacity,hits,misses,hit_rate,bytes}`; `/v1/models` adds `model_format`/`slots`. Single-slot default (`--slots 1` / no flags) keeps byte-compatible behavior and dispatch. Verified: 4 concurrent SSE clients match sequential B=1 greedy on v1 and v2, `--serve --mtp` + `--tokenizer` + pool, 16K `--slots 4` max RSS **9.42 GiB**; all pre-W6 serve tests, `unit_gates` 279, and 12/12 v1 parity suites pass. Scheduler hook for Track-2 batched decode: `bind_slot`/`save_bound_scalars` keep per-slot state addressable and the scheduler loop's single-slot step is the replacement point for a batched decode step.

<details>
<summary><b>vs llama.cpp (Falcon-E-1B) & Short-Prompt MLX Coverage</b></summary>

![Head-to-Head: Ours vs Official MLX and llama.cpp Metal](plots/vs_mlx_llamacpp_m5pro.png)

Short prompts (`64–96` generated tokens), same Apple M5 Pro (48 GB), greedy `temp=0`: `mlx-lm 0.31.3` (`mlx 0.32.2`) for 1.7B/4B/8B, `mlx-vlm` + PrismML bundled runtime (`mlx 0.32.3`) for 2-4B and 2.5-27B.

| Model | Prompt / Mode | Official MLX (`tok/s` / Load) | Ours: GPU / Wall (`tok/s` / Load) | **Ours / MLX** |
| --- | --- | ---: | ---: | ---: |
| **`Ternary-Bonsai-1.7B`** | Base (`64 tok`) | `338.7` / `0.35 s` | **401.3 / 399.0** / **`0.18 s`** | **`1.18×`** (`1.9×` load) |
| **`Ternary-Bonsai-4B`** | Base (`64 tok`) | `171.9` / `0.39 s` | **198.5 / 198.1** / **`0.22 s`** | **`1.15×`** (`1.8×` load) |
| **`Ternary-Bonsai-8B`** | Base (`64 tok`) | `105.0` / `0.48 s` | **114.8 / 114.7** / **`0.43 s`** | **`1.09×`** (`1.1×` load) |
| **`Ternary-Bonsai-2-4B`** | Base (`64 tok`, `had=512`) | `117.8` / `1.15 s` | **151.6 / 151.4** / **`0.21 s`** | **`1.29×`** (`5.5×` load) |
| **`Ternary-Bonsai-2.5-27B`** | `Apollo` Base (`64 tok`) | `29.8` / `1.35 s` | **32.8 / 32.8** / **`1.26 s`** | **`1.10×`** |
| **`Ternary-Bonsai-2.5-27B`** | `Apollo` MTP `K=1 / K=2 / Adapt` | `36.8 / 33.7 / —` | **47.6 / 51.6 / 51.5** GPU (`46.6 / 50.5 / 50.4` wall) | **`1.40×` / `1.37×`** (`Adapt` vs `K=1`) |
| **`Ternary-Bonsai-2.5-27B`** | `Chat` Base (`96 tok`) | `29.2` | **32.6 / 32.6** | **`1.12×`** |
| **`Ternary-Bonsai-2.5-27B`** | `Chat` MTP `K=1 / K=2 / Adapt` | `37.3 / 32.2 / —` | **48.1 / 49.9 / 51.5** GPU (`47.0 / 48.8 / 50.4` wall) | **`1.38×` / `1.35×`** (`Adapt` vs `K=1`) |
| **`Ternary-Bonsai-2.5-27B`** | `ChatCode` Base (`96 tok`) | `28.2` | **32.6 / 32.6** | **`1.16×`** |
| **`Ternary-Bonsai-2.5-27B`** | `ChatCode` MTP `K=1 / K=2 / Adapt` | `40.8 / 43.5 / —` | **52.8 / 55.2 / 57.5** GPU (`51.7 / 54.0 / 56.3` wall) | **`1.32×` / `1.29×`** (`Adapt` vs `K=2`) |

`llama.cpp` Metal (`llama-bench`, build `7fe450e19` / `ggml 0.25.3`) on `Falcon-E-1B-Instruct` (Ollama's exact inference backend; `ollama` CLI not installed, so `llama-bench` is its upper bound without HTTP/runner overhead):

| Runtime / Format | Footprint | Decode (`tg64`) | **Speedup (GPU / Wall)** | Prefill (`pp128`) |
| --- | ---: | ---: | ---: | ---: |
| `llama.cpp` `Q4_K_M` | `996.6 MiB` | `196.2 ± 2.1 tok/s` | `1.00×` | `4,085.6 tok/s` |
| `llama.cpp` `Q2_K` | `626.5 MiB` | `257.0 ± 4.3 tok/s` | `1.00×` | `4,018.5 tok/s` |
| **Our `ternary_llm` (`base243` + `q4`, `d=4`)** | `1.14 + 0.03 GB` GPU | **423.6 / 422.6 tok/s** | **`2.16×` / `2.15×` vs `Q4_K_M`** · **`1.65×` / `1.64×` vs `Q2_K`** | **`5,641–6,649 tok/s`** (**`1.38–1.63×`**) |

</details>

<details>
<summary><b>W8A8 Quality Audit Details</b></summary>

Stdlib-only `scripts/audit_w8a8_quality.py` runs `build/bonsai2_llm` sequentially in default W8A8 and `--prefill-fp16` modes on 10 pre-tokenized prompts (Python, C++, math, English/Russian prose, mixed technical; 203–4096 tokens; 512/2048/4096 exercise `C=512` chunking). It captures final-token logits with `--dump-logits` (raw FP32 `V=248320`; audit-only, incompatible with `--mtp`/`--serve`/`--save-prefix`) and compares default 32-token greedy runs.

- **Divergent greedy cases:** `math_reasoning` (NRMSE `0.65%`, cosine `0.9999816`, top-1 matches; diverges at token 2: `248045` vs `248068`); `long_4096_outlier_mix` (NRMSE `1.59%`, max-abs `0.2363`, top-5 identical; diverges at token 2: `38745` vs `183859`).
- **Worst logits, still exact greedy:** `long_2048_outlier_mix` NRMSE `3.27%`, max-abs `1.4543`, cosine `0.9994671`, top-1 matches, 32/32 greedy.
- **Zero speed regression (default W8A8, daemon pairs=2):** `pp512 678.2` vs `674.9`, `pp2048 646.9` vs `647.8`, `pp4096 606.0` vs `606.3 tok/s`, parity PASS; `unit_gates 265+14 PASS`; `bonsai2_pp300_parity PASS`.

</details>

<details>
<summary><b>Kernel Roofline & Microbenchmarks</b></summary>

All kernel benchmarks use **cold-DRAM ring timing** (`≥ 280 MB` distinct buffers), cached `MPSMatrixMultiplication` (FP16) references, and batched Metal GPU timestamps (`GPUStartTime`/`GPUEndTime`).

![DualTernaryLinear Sweep — Throughput and Effective Bandwidth vs M](plots/dual_ternary_sweep.png)

![Decode Speedup vs 2-bit GEMV](plots/decode_speedup_vs_2bit.png)

**DualTernaryLinear: exact block-160 vs `MPSMatrixMultiplication` (FP16):**

| Shape (`N×K`) | Cold `M*` | `M=1` `2-bit` | `M=1` `base243_lut` | `M=1` `MPS FP16` | `M=16` `int4_mpp` | `M=32` `int4_mpp` | `M=32` `MPS FP16` | `M=1024` `int4_mpp` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | `16` | 68.4 µs (234 GB/s) | **64.2 µs (196 GB/s)** | 428.8 µs | **380.9 µs** | 439.0 µs (8.6 TF/s) | **437.2 µs (8.6 TF/s)** | 7.37 ms (16.3 TF/s) | **4.06 ms (29.6 TF/s)** |
| `14336×4096` | `16` | **61.6 µs (281 GB/s)** | 65.0 µs (196 GB/s) | 413.3 µs | **298.4 µs** | **322.2 µs (11.7 TF/s)** | 473.3 µs (7.9 TF/s) | 6.93 ms (17.4 TF/s) | **3.77 ms (31.9 TF/s)** |
| `5120×17408` | `16` | 100.2 µs (240 GB/s) | **96.8 µs (197 GB/s)** | 659.9 µs | **510.1 µs** | **508.9 µs (11.2 TF/s)** | 695.4 µs (8.2 TF/s) | 11.86 ms (15.4 TF/s) | **7.08 ms (25.8 TF/s)** |

Footprint (`ProductionMinimal`, `Base-243` + `int4_mpp` + scales): `5.83 / 5.89 / 5.81 bpw` for `4096×14336` / `14336×4096` / `5120×17408`. Block-160 `gemm_int4_mpp` (`15.4–17.4 TF/s`) trails `MPS FP16` (`25.8–31.9 TF/s`) at `M=128..1024` because per-160 scales need a second `cooperative_tensor<float>`.

**Per-channel BitNet b1.58 MPP (with dynamic INT8 `X` quantization):**

| Shape (`N×K`) | `M=64` `w4a8` (`4.0 bpw`) | `M=64` `MPS FP16` | `M=128` `w4a8` | `M=128` `MPS FP16` | `M=512` `w8a8` | `M=512` `MPS FP16` | `M=1024` `w8a8` | `M=1024` `MPS FP16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096×14336` | **240.3 µs (31.3 TOP/s)** | 526.9 µs | **377.7 µs (39.8 TOP/s)** | 597.3 µs | **1.15 ms (52.2 TOP/s)** | 1.96 ms | **2.22 ms (54.2 TOP/s)** | 4.06 ms |
| `14336×4096` | **192.1 µs (39.1 TOP/s)** | 500.4 µs | **315.2 µs (47.7 TOP/s)** | 562.3 µs | **1.01 ms (59.7 TOP/s)** | 1.88 ms | **2.02 ms (59.6 TOP/s)** | 3.77 ms |
| `5120×17408` | **368.8 µs (30.9 TOP/s)** | 822.7 µs | **579.3 µs (39.4 TOP/s)** | 935.2 µs | **1.64 ms (55.5 TOP/s)** | 3.01 ms | **3.43 ms (53.2 TOP/s)** | 7.08 ms |

`gemm_w4a8_mpp_perch` beats `MPS FP16` by **2.2×–2.6× at `M=64`**; `gemm_w8a8_mpp_perch` reaches **53–60 TOP/s** (**1.8×–2.1× faster than `MPS FP16`** at `M=512..1024`). Metal 3.1 `simdgroup_matrix<half,8,8>` caps at `7.63 TF/s` on M5 Pro vs Metal 4.x `mpp::tensor_ops::matmul2d` at `31.6 TF/s` (FP16/INT4) and `60+ TOP/s` (INT8).

**BitNet-b1.58-2B-4T optimization progression & FP16 overflow fix:**

| Configuration | Active Weights + `lm_head` | Decode (GPU / Wall) | Key Change |
| --- | ---: | ---: | --- |
| `fp16` `lm_head` + `2-bit` | 1.63 + 0.66 GB | 6.65 ms (**150.3 tok/s**) | Initial live runner |
| `q4` `lm_head` + `base243` (blk-160) | 1.52 + 0.16 GB | 4.68–4.78 ms (**209.0–213.7 tok/s**) | 4-bit `lm_head` |
| **`q4` `lm_head` + `base243`** | **1.49 + 0.16 GB** | **3.05 / 3.41 ms (328.1 / 293.2 tok/s)** | **2 KB `half4[256]` LUT (`PIPE=true`) + 512T `ffn_act_subnorm_m1` + `lm_head nosx` (281–287 GB/s)** |

Naive FP16 overflows on `BitNet-2B-4T`: `relu(gate)² * up` reaches `8.29 × 10⁹` in Layer 0 and residuals hit `132,167` (> FP16 max `65,504`); solved with zero extra memory via FP32 max-abs scaling in `ffn_act_subnorm_f16` + `0.125×` residual scaling (`eps' = eps / 64`). Micro-notes: `half4[256]` LUT (`2.01 ms`) beat `TQ1_0` (`2.75 ms`); `PIPE=false` saved `−204 µs`; `--icb` (64/64 exact) showed the `~330 µs` wall−GPU gap is Metal's `commit`/`waitUntilCompleted` round-trip. `ternary_block_bench`: **14/14 PASS** (`nrmse 0.00048–0.00187` FP16/BF16, `0.01251–0.02011` W4A8/W8A8); BitNet-2B `123.2 µs/L` / `2,437.5 µs/L` (`7,001.8 tok/s`); Llama-3-8B `221.6 µs/L` (`141.0 tok/s`) / `1,545.1 µs/L` (`M=128`, `2,588.9 tok/s`) / `2,510.9 µs/L` (`M=256`, `3,186.1 tok/s`).

</details>

<details>
<summary><b>Repository Layout</b></summary>

```text
CMakeLists.txt
include/ternary/
  packer.hpp               # Base-243, 2-bit, INT4/INT8 tile packers
  dual_linear.hpp          # DualTernaryLinear (ProductionMinimal / BenchmarkAll)
  transformer_block.hpp    # Zero-allocation single-encoder transformer block
src/
  packer.cpp               # Packing & layout preparation
  dual_linear.mm           # Metal buffers, MPS ref, cold-ring calibration
  transformer_block.mm     # Block encoding & 2-layer fused residual pipeline
  llm_main.mm              # ternary_llm (LOCT v1/v2, lm_head modes, --icb, SpecDec)
  bonsai2_main.mm          # bonsai2_llm (GDN+FullAttn+FWHT+MTP, chunked prefill, OTF W8A8, --serve, B2PFX002)
  bonsai2_mtp.hpp          # BM2MTP01 Q4 g32 draft head + tail-only MTP prefill
  bench_main.cpp           # 265-test verifier & M=1..1024 sweep
  block_bench_main.cpp     # 14-test block verifier & cold-ring bench
shaders/
  kernels.metal            # Base-243 half4 LUT, SWAR 2-bit, g128, Metal 3.1 GEMMs, SpecDec verify
  kernels_mpp.metal        # Metal 4.x mpp::tensor_ops INT4/INT8/W4A8/W8A8 GEMMs
  block_ops.metal          # RMSNorm, RoPE, GQA, SubLN, Q4/g128 lm_head, ICB kernels, SpecDec verify
  qwen35_ops.metal         # 1-barrier FWHT+NOSX, m1..m4 GEMV, top-2 margin, GDN pool, tiled FullAttn, batched 16-way Split-KV, Q4 MTP
  qwen35_mpp.metal         # Metal 4.0 OTF 2bit_g128 -> threadgroup half (FP16) / int8 (W8A8) -> matmul2d
scripts/
  convert_bitnet.py        # BitNet-b1.58-2B-4T -> .loct
  convert_falcon_e.py      # Falcon-E-1B-Instruct -> .loct
  convert_bonsai.py        # Ternary-Bonsai 1.7B/4B/8B -> LOCT v2 .loct
  convert_bonsai2.py       # Ternary-Bonsai 2/2.5 -> .bq35
  convert_bonsai2_mtp.py   # MTP v2 safetensors -> .bm2
  run_bitnet.py            # Tokenizer/chat CLI wrapper (--chat-format bitnet|qwen)
  bench_my_mac.sh          # One-command community benchmark row
  audit_w8a8_quality.py    # Stdlib W8A8 vs --prefill-fp16 logit & greedy quality audit
  bench_mlx_stage9.py      # Official MLX comparison harness
  bench_daemon.py          # Single-GPU interleaved A/B benchmark daemon
  plot.py / plot_ladder.py / plot_vs_baselines.py / plot_mlx_stage10.py  # Charts
  test_prefix_cache.sh / test_sse_server.sh / test_serve_hardening.sh   # Prefix + SSE tests
  test_serve_mtp.sh / test_serve_tokenizer.sh                            # Serve MTP + BPE tokenizer tests
  test_serve_tools.sh                                                    # OpenAI tools/tool_calls (v1+MTP, v1 base, v2+MTP)
  test_serve_multislot.sh / test_serve_multislot.py                      # W6 multi-slot pool + prefix fork + v1/v2/MTP/tokenizer
  test_sse_overlap.sh / test_longctx_8k_stage10.sh / test_agentic_sse_stage10.sh  # Live tests
plots/
  scaling_ladder_m5pro.png
  mlx_stage10_m5pro.png
  vs_mlx_llamacpp_m5pro.png
  dual_ternary_sweep.png
  decode_speedup_vs_2bit.png
```

</details>
