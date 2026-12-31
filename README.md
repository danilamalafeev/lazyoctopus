<div align="center">

# Ternary Metal Engine

Zero-dependency C++20 + Metal 4.1 inference engine for 27B ternary `Qwen3.5` / `Bonsai-2.5` (and `1B–8B` ternary models) on Apple Silicon.

![C++20](https://img.shields.io/badge/C%2B%2B-20-0F766E?style=flat-square)
![Metal 4.1](https://img.shields.io/badge/Metal-4.1%20MPP-0284C7?style=flat-square)
![Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon-1E293B?style=flat-square)
![Zero Dependencies](https://img.shields.io/badge/Runtime-Zero%20Dependencies-D97706?style=flat-square)

</div>

- **`180.5 tok/s`** aggregate decode at **`B=16`** (`pos=512`, `v1 2-bit`, `Wave 9` native M5 `BM=16` `int2b_format` MPP; **`165.2 tok/s`** at `pos=2048`, **`126.2 tok/s`** at `pos=8192` in `13.32 GiB` RSS) and **`149.9 tok/s`** at **`B=8 + Batched K=1 MTP`** (`v2`, `pos=2048`, `10.61 GiB` at `pos=8192`).
- **`61.4 tok/s`** single-stream decode (`B=1 + Adaptive MTP`, `pos=2048`, `v2 Base-243`) in **`6.95 GiB`** max RSS across `512–8192` (`1.41×` faster and `>2.1 GiB` smaller than official `mlx_vlm`; up to **`1.61×`** at `pos=8192`, **`55.1` vs `34.2 tok/s`**).
- **`103.9 tok/s`** aggregate decode at `B=8` (`pos=512`, `v1 2-bit`) via Wave 8 narrow `int2b_format` MPP (**`3.48×`** vs single-stream `mlx_vlm`, **`10.15 GiB`** max RSS; **`86.9 tok/s`** at `pos=8192`).
- **`603.1` / `639.3 tok/s`** live HTTP serve aggregate throughput (prompt+gen) at **`4×16K`** (`11.24 GiB`) and **`8×8K`** (`12.26 GiB`) concurrent slots (Wave 9 adaptive `1024/256` serve slicing lifts `v2 8×8K`/`4×16K` prefill **`1.17–1.18×`** vs fixed 256).
- **Native zero-copy [`AsyncReasoning`](#asyncreasoning-zero-copy-virtualkv):** concurrent **Thinker + Writer** decoding via unrotated-K + on-the-fly RoPE `VirtualKV` (`0 B` KV copied) with live mid-thought injection; on **27B `v2` + Solo Adaptive MTP + `DualB2` Batched MTP (`K=1`)**, the recorded `17×23 → 17×24` demo drops from `13.36 s` (`31.0 tok/s`) to **`9.05 s` (`45.8 tok/s`, `1.48×`, `TTFA 928 ms`)**, while `MATH-500` `n=25` (NO-MTP baseline) speeds up **`TTFA p50` by `60.4×` (`4B`) / `3.57×` (`27B`)**.
- **`0.0208% / 0.0207%` NRMSE** vs FP32 exact reference (`v1` / `v2`), **`100%` greedy agreement** (`128/128` at `B=8`, `16/16` exact & zero NIAH bleeds at `B=16`), **`279` unit gates**, and `MTL_SHADER_VALIDATION=1` clean.

## Live Demos

Real-time (`1.0×`) recordings from live `bonsai2_llm --serve` on an Apple M5 Pro (no timelapse, no synthetic metrics):

- **16-slot swarm `B=16` (`v1 2-bit`, Wave 9 `BM=16`, 16 slots):** [▶ `demo_16_xmas_final.mp4`](demo_16_xmas_final.mp4) — 13.6 s, 16 concurrent slots crafting 48 New Year ornaments & wishes in one stream per slot (3 ornaments each, live glyph trajectory links), `Avg 106.6 | Peak 176.0 tok/s`, `1,433` tokens, `RSS 11.36 GiB`.
- **Single-stream `B=1` (27B, `v2 Base-243` + MTP, 1 slot):** [▶ `demo_1_chat_final.mp4`](demo_1_chat_final.mp4) — 12.9 s, `59.4 tok/s`, `TTFT 441 ms`, `RSS 6.91 GiB`; live `LazySegTree` C++20 generation.
- **8-slot swarm `B=8` (`v1 2-bit`, `8×8K`, 8 slots):** [▶ `demo_8_sorts_final.mp4`](demo_8_sorts_final.mp4) — 20.7 s, 8 concurrent sorting algorithms, `8/8 PASS 50/50`, `Avg 69.5 | Peak 80.0 tok/s`, `RSS 10.86 GiB`.
- **AsyncReasoning 27B (`v2 Base-243` + MTP+DMTP, live mid-thought injection):** [▶ `media/bonsai_async_realtime.mp4`](media/bonsai_async_realtime.mp4) — 9.05 s real-time compute (11.25 s w/ hold), 1920×1080 60 fps, `45.8 tok/s` (`1.48×` vs `13.36 s` / `31.0 tok/s` NO-MTP), `TTFA 928 ms`, mid-flight redirect `17×23 → 17×24` (`step 22`), `10` mode checks (`3 yes / 7 no`), `\boxed{408}`, **`kv_bytes_copied: 0 B`**, `RSS 7.90 GiB`.

[![AsyncReasoning 27B MTP+DMTP live mid-thought injection demo](media/bonsai_async_realtime.gif)](media/bonsai_async_realtime.mp4)

[![16-slot B=16 Wave 9 BM=16 live demo](demo_16_xmas_final.gif)](demo_16_xmas_final.mp4)

| Single-stream `B=1` | 8-slot swarm `B=8` |
| :---: | :---: |
| [![Single-stream B=1 live demo](demo_1_chat_final.gif)](demo_1_chat_final.mp4) | [![8-slot swarm B=8 live demo](demo_8_sorts_final.gif)](demo_8_sorts_final.mp4) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/throughput_scaling_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/throughput_scaling_light.png">
  <img alt="Throughput scaling and format crossover at pos=512: bonsai2_llm vs official mlx_vlm" src="docs/assets/throughput_scaling_light.png" width="100%">
</picture>

## Benchmarks vs. Official `mlx_vlm`

All measurements ran on the same **Apple M5 Pro** (20 GPU cores, 48 GiB unified memory, 289.30 GB/s measured DRAM read ceiling, macOS 27.2.1) with `Ternary-Bonsai-2.5-27B`, greedy `temp=0`, 64 generated tokens per run, deterministic token-id prompts, and interleaved ordering with thermal cooldowns against official `mlx-vlm 0.7.4` (`mlx 0.32.3`, `mlx_lm 0.31.3`).

| Regime | Best Format | `bonsai2_llm` Wall (GPU) | `mlx_vlm` Ref | Speedup | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| `B=1` plain (`pos=512`) | `v2 Base-243` | `38.40` (`38.50`) tok/s | `29.83` tok/s | **`1.29×`** | `6.12 GiB` |
| `B=1 + MTP` (`pos=512`) | `v2 Base-243` | `51.10` (`52.80`) tok/s | `34.59` tok/s | **`1.48×`** | `6.95 GiB` |
| `B=1 + MTP` (`pos=2048`) | `v2 Base-243` | `61.35` (`63.40`) tok/s | `43.38` tok/s | **`1.41×`** | `6.95 GiB` |
| `B=1 + MTP` (`pos=8192`) | `v2 Base-243` | `55.10` (`56.70`) tok/s | `34.23` tok/s | **`1.61×`** | `6.95 GiB` |
| `B=4 + MTP` default (`pos=512`) | `v1 2-bit` | `86.84` (`87.38`) tok/s | `29.83`* tok/s | **`2.91×`** | `9.61 GiB` |
| `B=8` narrow MPP (`pos=512`) | `v1 2-bit` | `103.91` (`105.46`) tok/s | `29.83`* tok/s | **`3.48×`** | `10.15 GiB` |
| `B=8` narrow MPP (`pos=8192`) | `v1 2-bit` | `86.88` (`87.96`) tok/s | `27.65`* tok/s | **`3.14×`** | `10.15 GiB` |
| Serve `4×16K` (prompt+gen) | `v2 Base-243` | `603.1` total tok/s | —* | — | `11.24 GiB` |
| Serve `8×8K` (prompt+gen) | `v2 Base-243` | `639.3` total tok/s | —* | — | `12.26 GiB` |

<sub>`*mlx_vlm is single-stream only; its single-stream base decode is used as the aggregate baseline for multi-slot regimes. Peak RSS is the max `/usr/bin/time -l` resident set size across `512–8192` for each regime.`</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed_vs_memory_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/speed_vs_memory_light.png">
  <img alt="Decode throughput versus peak RSS memory footprint across regimes" src="docs/assets/speed_vs_memory_light.png" width="100%">
</picture>

Single-layout weights avoid `Layout B` duplication: `v2 Base-243` runs `B=1` plain in `6.12 GiB` (`2.68 GiB` below `mlx_vlm`) and `B=1 + MTP` in `6.95 GiB` (`2.11 GiB` below `mlx_vlm`). Even `B=8` concurrent decode fits in `8.98 GiB` (`v2`) or `10.15 GiB` (`v1`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/context_scaling_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/context_scaling_light.png">
  <img alt="Decode throughput across 512 to 8192 context lengths" src="docs/assets/context_scaling_light.png" width="100%">
</picture>

With 48 linear-attention GDN layers (constant state size) and Split-KV across the 16 FullAttn layers, throughput decays gently with context: `B=8` holds **`86.9 tok/s`** wall (`88.0` GPU) at `pos=8192` on `v1`, and `B=1 + MTP` holds **`55.1 tok/s`** (`1.61×` vs `mlx_vlm` MTP) on `v2`.

<details>
<summary><strong>Full Benchmark Tables &amp; Methodology</strong></summary>

#### Official `mlx_vlm` baseline (single stream, 64 generated tokens)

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

#### `B=1` prefill vs `mlx_vlm`

| Model | P | Ours prefill tok/s | Ours TTFT ms | MLX prefill tok/s | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1) | 512 | 915.76 [915.48–916.04] | 559.1 [558.9–559.3] | 441.75 [441.25–442.25] | 2.07× |
| BQ350001 (v1) | 2048 | 938.21 [938.08–938.34] | 2182.9 [2182.6–2183.2] | 448.22 [447.81–448.63] | 2.09× |
| BQ350001 (v1) | 8192 | 890.95 [890.49–891.41] | 9194.7 [9189.9–9199.4] | 423.81 [420.94–426.68] | 2.10× |
| BQ350002 (v2) | 512 | 749.36 [749.11–749.61] | 683.2 [683.0–683.5] | 441.75 [441.25–442.25] | 1.70× |
| BQ350002 (v2) | 2048 | 952.82 [951.40–954.24] | 2149.4 [2146.2–2152.6] | 448.22 [447.81–448.63] | 2.13× |
| BQ350002 (v2) | 8192 | 905.01 [904.61–905.42] | 9051.8 [9047.8–9055.8] | 423.81 [420.94–426.68] | 2.14× |

#### `B=1` plain / Adaptive MTP vs `mlx_vlm`

| Model | P | Ours plain wall [GPU] | MLX base | Ratio | Ours +MTP wall [GPU] | MLX MTP | Ratio | MTP accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1) | 512 | 33.90 [33.90] | 29.83 | 1.14× | 49.60 [51.15] | 34.59 | 1.43× | 71.4% |
| BQ350001 (v1) | 2048 | 33.55 [33.60] | 29.35 | 1.14× | 59.65 [61.45] | 43.38 | 1.37× | 100.0% |
| BQ350001 (v1) | 8192 | 31.80 [31.90] | 27.65 | 1.15× | 52.25 [53.70] | 34.23 | 1.53× | 93.2% |
| BQ350002 (v2) | 512 | 38.40 [38.50] | 29.83 | 1.29× | 51.10 [52.80] | 34.59 | 1.48× | 71.4% |
| BQ350002 (v2) | 2048 | 37.80 [37.90] | 29.35 | 1.29× | 61.35 [63.40] | 43.38 | 1.41× | 100.0% |
| BQ350002 (v2) | 8192 | 35.70 [35.75] | 27.65 | 1.29× | 55.10 [56.70] | 34.23 | 1.61× | 95.5% |

#### `B=4 + Batched MTP (K=1, default auto-gate ON)` vs `mlx_vlm`

| Model | P | Aggregate GPU tok/s | Aggregate wall tok/s | Per-slot wall | MLX base | Ratio | MTP accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1) | 512 | 87.38 [87.19–87.57] | 86.84 [86.66–87.02] | 21.71 | 29.83 | 2.91× | 77.5% |
| BQ350001 (v1) | 2048 | 80.07 [79.50–80.64] | 78.75 [78.20–79.30] | 19.69 | 29.35 | 2.68× | 58.2% |
| BQ350001 (v1) | 8192 | 69.65 [69.56–69.73] | 68.64 [68.57–68.71] | 17.16 | 27.65 | 2.48× | 55.6% |
| BQ350002 (v2) | 512 | 79.70 [79.59–79.81] | 79.15 [79.00–79.30] | 19.79 | 29.83 | 2.65× | 77.5% |
| BQ350002 (v2) | 2048 | 72.06 [72.00–72.13] | 70.93 [70.87–70.98] | 17.73 | 29.35 | 2.42× | 58.2% |
| BQ350002 (v2) | 8192 | 63.67 [63.58–63.77] | 62.80 [62.70–62.89] | 15.70 | 27.65 | 2.27× | 55.6% |

#### `B=8` narrow `int2b_format` MPP batched decode vs `mlx_vlm`

| Model | P | Aggregate GPU tok/s | Aggregate wall tok/s | Per-slot wall | MLX base | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BQ350001 (v1) | 512 | 105.46 [104.56–106.36] | 103.91 [103.04–104.78] | 12.99 | 29.83 | 3.48× |
| BQ350001 (v1) | 2048 | 102.16 [101.87–102.44] | 100.71 [100.43–100.98] | 12.59 | 29.35 | 3.43× |
| BQ350001 (v1) | 4096 | 97.45 [97.45–97.45] | 96.14 [96.14–96.14] | 12.02 | 28.75 | 3.34× |
| BQ350001 (v1) | 8192 | 87.96 [87.96–87.96] | 86.88 [86.88–86.88] | 10.86 | 27.65 | 3.14× |
| BQ350002 (v2) | 512 | 95.21 [95.02–95.40] | 93.87 [93.66–94.08] | 11.73 | 29.83 | 3.15× |
| BQ350002 (v2) | 2048 | 91.39 [91.21–91.58] | 90.16 [89.96–90.35] | 11.27 | 29.35 | 3.07× |
| BQ350002 (v2) | 4096 | 87.11 [87.11–87.11] | 85.98 [85.98–85.98] | 10.75 | 28.75 | 2.99× |
| BQ350002 (v2) | 8192 | 80.35 [80.35–80.35] | 79.39 [79.39–79.39] | 9.92 | 27.65 | 2.87× |

#### Peak RSS matrix (`/usr/bin/time -l` max RSS, GiB)

| Regime | v1 | v2 | MLX |
| --- | ---: | ---: | ---: |
| `B=1` plain | 7.234 | 6.118 | 8.795 |
| `B=1 + MTP` | 8.068 | 6.952 | 9.062 |
| `B=4 + MTP` default | 9.609 | 8.436 | — |
| `B=8` narrow MPP | 10.151 | 8.978 | — |

#### Live serve concurrency (`v2 Base-243`, `--serve --batch-decode --batch-mtp`)

| Case | Slots | Max seq | Prompt len | Gen tok | Wall s | Total tok/s (prompt+gen) | Gen tok/s | Peak RSS GiB | `max_b / slots` | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `v2:4x16K` | 4 | 16384 | 16352 | 16 | 108.6 | 603.1 | 0.59 | 11.238 | 4/4 | none |
| `v2:8x8K` | 8 | 8192 | 8160 | 16 | 102.3 | 639.3 | 1.25 | 12.264 | 8/8 | none |

#### Methodology & caveats

- Deterministic prompt ids `((i*1103515245+12345)%50000)+100` (batch slots `k>0` offset by `+k*7919`), greedy `temp=0`, 64 generated tokens, fresh process per measurement. Every GPU subprocess is serialized via `fcntl.flock` on `/tmp/m5_gpu.lock` with rotated interleaving and thermal cooldowns (`1.5 s/run`, `4.0 s` at `P>=4096`).
- Ours `B=4`/`B=8` use `--batch-spec --prefill-chunk 512` with default auto-gate / narrow MPP (no env overrides) and report `BATCH_STATS` aggregate decode tok/s (prefill excluded from decode tok/s).
- **`mlx_vlm` caveat (measured as-is):** `mlx_vlm 0.7.4` applies `lm_head` over the full prefill sequence instead of the last token only, inflating MLX prefill TTFT and allocator peak. Ours computes last-token `lm_head` only.
- Reproduce benchmarks: `python3 scripts/bench_vs_mlx_final.py` (raw JSON: `.research/FINAL_BENCH_VS_MLX.json`).
- Regenerate README charts: `uv run --offline --with matplotlib python3 scripts/generate_readme_charts.py`.

</details>

### Wave 9 Improvements (`BM=16` / `B≤16` / `B=5..8` Batched MTP / Chunkwise WY Prefill)

Built on top of the Wave 8 baseline above (same Apple M5 Pro, `MTL_SHADER_VALIDATION=1` clean, exact greedy parity across `v1` and `v2`):

- **Native M5 `BM=16` narrow `int2b_format` MPP (`BN=32, NSG=2`):** extends batched decode to **`B<=16`** and Batched `K=1` MTP to **`B=5..8`** (`M<=16`). Step-bench aggregate throughput:

| Regime | Format | `pos=512` | `pos=2048` | `pos=4096` | `pos=8192` | `8K` RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `B=12` plain (`BM=16`) | `v1 2-bit` | `150.4 tok/s` | `140.1 tok/s` | `126.5 tok/s` | `110.2 tok/s` | — |
| `B=16` plain (`BM=16`) | `v1 2-bit` | **`180.5 tok/s`** | **`165.2 tok/s`** | **`147.2 tok/s`** | **`126.2 tok/s`** | `13.32 GiB` |
| `B=16` plain (`BM=16`) | `v2 Base-243` | **`166.9 tok/s`** | **`154.7 tok/s`** | **`141.8 tok/s`** | **`122.2 tok/s`** | `12.15 GiB` |
| `B=8 + Batched MTP` | `v1 2-bit` | **`149.3 tok/s`** (`1.39×`) | **`147.7 tok/s`** (`1.41×`) | `127.5 tok/s` (`1.24×`) | **`126.7 tok/s`** (`1.35×`) | `11.78 GiB` |
| `B=8 + Batched MTP` | `v2 Base-243` | **`148.8 tok/s`** (`1.38×`) | **`149.9 tok/s`** (`1.46×`) | `124.5 tok/s` (`1.27×`) | **`120.1 tok/s`** (`1.42×`) | `10.61 GiB` |

- **Chunkwise WY MPP GDN prefill (`shaders/qwen35_gdn_wy.metal`):** `C=32` 3-kernel pure-TG WY recurrence with register-resident FP32 `S_acc` and in-place `U_tg` decay cuts GDN prefill recurrence **`2.04×`** (`46.7 → 22.9 ms` at `M=512`), delivering **`+4.03–4.77%`** end-to-end prefill across `pp512/pp2048/pp4096` (`7/7` exact greedy parity on `v1+v2`).
- **Balanced Base-243 OTF unpack + adaptive serve slicing:** 50/50 Phase 1/2 unpack split (`13+13` LUTs) lifts `v2 pp512` from `725.6 → 829.2 tok/s` (**`1.14×`**); adaptive `1024/256` serve prefill slicing lifts `v2 8×8K` (`709.9 → 827.8 tok/s`, **`1.17×`**) and `v2 4×16K` (`663.2 → 780.3 tok/s`, **`1.18×`**) vs fixed `256`, with safe `M%32` CLI W8A8 chunking.
- **Single concurrent compute encoder + fused `lm_head` argmax:** merges batched decode / paired MTP verify GDN wave tails (**`+3.3–3.6%`** on `B=8`) and extends narrow `int2b_format` MPP `lm_head` with fused TG argmax (`v1 M=5..8`, `v2 M=6..8`).
- **Parity:** `16/16` exact MPP vs scalar at `pos=512/2048`, `16/16` NIAH hits with `0` bleeds (`v1+v2`), `B=5..8` batched MTP self-consistency PASS (`v1+v2`), `test_wave8_batched.py all --model both` PASS, `unit_gates` PASS.

## Why It's Fast

```mermaid
flowchart LR
    W["Single-layout weights: v2 Base-243 (1.75 bpw, 5.94 GB) or v1 2-bit g128 (2.125 bpw, 7.20 GB)"]
    W --> D{"Active rows M"}
    D -->|"B=1..4 (DRAM-bound)"| S["Exact scalar GEMV + Adaptive/Batched K=1 MTP"]
    D -->|"M=8 (B=8 or B=4 MTP verify)"| M["Metal 4.1 int2b_format mpp::tensor_ops::matmul2d"]
    S --> H["48 GDN (O(1) slot rollback) + 16 FullAttn (Split-KV)"]
    M --> H
    H --> P["OpenAI HTTP/SSE serve pool (--slots 1..8, LRU prefix pool)"]
```

- **Single-layout weights, zero duplication:** `BQ350002` Base-243 packs 5 trits/byte (`1.75 bpw`, `5.94 GB`) and `BQ350001` packs 2-bit `g128` (`2.125 bpw`, `7.20 GB`). Weights unpack on the fly into threadgroup memory (`<= 32 KB`) with no `Layout B` copy.
- **Format & dispatch crossover:** `B=1..4` stays DRAM-bound, so `v2 Base-243` wins via fewer bytes read and exact scalar GEMVs. At `M=8`, the Metal 4.1 narrow `int2b_format` MPP kernel (`BM=8, BN=32, BK=128, NSG=2`, FP32 per-group epilogue, 1 KB `v1` / 512 B `v2` LUTs) unlocks `103.9 tok/s` on `v1`, where simpler SWAR unpacking beats Base-243 division.
- **Hybrid attention with zero-copy rollback:** 48 linear-attention GDN layers use a slot-indexed 151 MB SSM state pool for `O(1)` rollback (pointer swap, no copies), paired with 16 FullAttn layers using Split-KV head-group decoding and chunked W8A8/FP16 prefill.
- **Batched MTP & multi-slot serve:** Default auto-gate enables batched `K=1` MTP for `B=2` and `B=4` at all positions (`B=3` at `pos>=8192`). The loopback-only HTTP/SSE server (`--slots 1..8`) decouples non-blocking socket I/O and keeps forkable LRU prefix snapshots (KV + GDN + MTP state) fingerprinted in RAM.

### Which Format to Pick?

| Format | Disk | Peak RSS (`B=1` / `B=8`) | Best Regime | `--prefill-fp16` | Conversion |
| --- | ---: | ---: | --- | --- | --- |
| **`v2 BQ350002`** (Base-243, `1.75 bpw`) | `5.94 GB` | `6.12 GiB` / `8.98 GiB` | `B=1`, `B=1 + MTP`, memory-tight serve (`4×16K`, `8×8K`) | No (W8A8 only) | `./build/bq35_to_v2` (CPU-only from `v1`) |
| **`v1 BQ350001`** (2-bit `g128`, `2.125 bpw`) | `7.20 GB` | `7.23 GiB` / `10.15 GiB` | `B=4 + MTP`, `B=8` aggregate throughput | Yes | `scripts/convert_bonsai2.py` (default) |

## AsyncReasoning (Zero-Copy VirtualKV)

Native C++20 / Metal port of `yandex-research/AsyncReasoning` inside `bonsai2_llm` — no PyTorch, no KV copies, and no re-prefill hacks when switching between **Thinker** and **Writer** or injecting mid-thought user corrections.

- **Zero-copy `VirtualKVView` (`include/ternary/virtual_kv.hpp`):** stores **unrotated (pre-RoPE) Keys** in a shared physical pool and applies partial RoPE at `virtual_pos` on the fly inside the Metal attention kernel (`kv_bytes_copied = 0 B`).
- **Exact GDN affine composition & `O(1)` rollback:** slot-indexed SSM state pool (`9` slots without `--mtp`, `12` slots with `--mtp`) with exact full-model VirtualKV parity (`vkv_diff = 0.000e+00`, `kv_copied = 0` on `4B` and `27B`; `ctest` `2/2 PASS`).
- **Solo Adaptive MTP + `DualB2` Batched MTP (`K=1`):** accelerates `T_ONLY` / `W_ONLY` (`k=1..2`, `--draft-k 0`) and `DualB2` (`M=4: [t0, t_draft, w0, w_draft]` via `q2_b243_m4`, `lm_arg_b243_m4`, and `run_mtp_batched(R, 2)`), plus fused VKV prefill (`gdn_wy`), keeping exact `T_eq / W_eq` greedy parity vs NO-MTP.

#### Fair `MATH-500` (`n=25`, NO-MTP baseline)

Measured via `scripts/bench_async_reasoning.py` (`check_interval=20`, Writer-only `\boxed{}`, isolated `os.wait4` peak RSS, `kv_bytes_copied = 0 B` across all runs; raw JSON in `results/bench_async_4b_25_b3072.json` and `results/bench_async_27b_25.json`):

| Model (Budget / `max_seq`) | Mode | `TTFA p50` (Speedup) | `TTFA p90` (Speedup) | Wall p50 / mean | `tok/s` (Writer) | Acc (`ok\|boxed`) | `eos` | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4B` (`3072 / 4096`) | Sync CoT | `20,262 ms` | `21,272 ms` | `21.14 / 17.27 s` | `145.7` (`18.0`) | `44.0%` (`11/11`) | `11/25` | `1,410 MB` |
| `4B` (`3072 / 4096`) | Async (NO-MTP)* | **`335.5 ms` (`60.39×`)** | **`4,524 ms` (`4.70×`)** | `15.03 / 16.30 s` | `154.5` (`63.2`) | `60.0%` (`15/15`) | `13/25` | `1,804 MB` |
| `27B v2` (`1024 / 3072`) | Sync CoT | `14,323 ms` | `30,348 ms` | `24.67 / 22.24 s` | `34.2` (`13.1`) | `60.0%` (`15/15`) | `14/25` | `6,220 MB` |
| `27B v2` (`1024 / 3072`) | Async (NO-MTP) | **`4,010 ms` (`3.57×`)** | **`22,613 ms` (`1.34×`)** | `35.80 / 30.23 s` | `32.7` (`17.1`) | `52.0%` (`13/13`) | `13/25` | `7,395 MB` |

<sub>`*4B Async NO-MTP recorded 3 subprocess errors out of 25 runs; KV overhead is +288 MB on 4B and +864 MB on 27B with 0 B KV copied. Full-sweep n=25 benchmarks above are NO-MTP baseline runs.`</sub>

#### `27B v2` `AsyncReasoning` + MTP + `DualB2` DMTP (`--draft-k 0`, exact parity)

Single-task exact-parity timings (`T_eq=True / W_eq=True` vs NO-MTP, `kv_bytes_copied = 0 B`, `Peak RSS 7.90 GiB` with 12 GDN slots + `266 MB` MTP weights):

| Task | NO-MTP → MTP+DMTP | Speedup | Throughput | `TTFA` | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| `17×23 → 17×24` (`inject@22`) | `9.78 s → 7.84 s` | **`1.25×`** | `44.0 tok/s` | `989 ms` | `T_eq / W_eq` |
| `precalculus/807` | `17.63 s → 13.64 s` | **`1.29×`** | `48.5 tok/s` | `989 ms` | `T_eq / W_eq` |
| `algebra/2584` | `16.87 s → 11.90 s` | **`1.42×`** | `48.2 tok/s` | `1,017 ms` | `T_eq / W_eq` |
| `number_theory/572` | `17.11 s → 12.54 s` | **`1.36×`** | `47.8 tok/s` | — | `T_eq / W_eq` |
| Demo trace (`17×23 → 17×24`, `\boxed{408}`) | `13.36 s → 9.05 s` | **`1.48×`** | **`45.8 tok/s`** | **`928 ms`** | `0 B` KV copied |

```bash
# 27B v2 AsyncReasoning + MTP+DMTP with live mid-thought injection
./build/bonsai2_llm --model models/bonsai-2.5-27b-v2.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --draft-k 0 --tokenizer "$TOKENIZER" --async-reasoning \
  --prompt 'What is 17 * 23? Put your final answer within \boxed{}.' \
  --ar-inject "22:Wait, change the problem to 17 * 24 instead." --max-new 512 --max-seq 3072

# Interactive Rich TUI, MATH-500 harness, and VirtualKV parity CTest suite
python3 scripts/async_live_demo.py --profile 27b
python3 scripts/bench_async_reasoning.py --profile 27b --limit 25 --budget 1024 --max-seq 3072
ctest --test-dir build --output-on-failure --verbose
```

Design & protocol spec: [`docs/ASYNC_REASONING_DESIGN.md`](docs/ASYNC_REASONING_DESIGN.md).

## Correctness & Verification

| Gate | Result | Source |
| --- | --- | --- |
| FP32 exact reference (`int2b_format` MPP) | NRMSE **`0.0208%`** (`v1`) / **`0.0207%`** (`v2`), max-abs `4.8e-4`, top-1 `80/80` rows (`10/10` prompts) | `.research/wave8_mma_report.md` |
| Greedy agreement vs `--batch-exact-scalar` | **`128/128 = 100%`**, `8/8` slots exact (`v1` + `v2`) | `.research/wave8_mma_report.md` |
| Slot invariance (`B=4`/`B=8`, short/long/mixed peers) | **`100%` bit-exact** (`v1` + `v2`) | `.research/wave8_mma_report.md` |
| NIAH isolation (`B=8` plain + `B=4` batched MTP) | **`8/8` + `4/4` PASS**, zero cross-slot bleed (`v1` + `v2`) | `.research/wave8_mma_report.md` |
| `exp_172` conv race fix & stress (`m0==0`-only carryover) | **`100/100` fresh-process parity** (incl. `20/20` `BONSAI_POISON_BUFFERS=1`), **`5/5` `MTL_SHADER_VALIDATION=1` clean** | `.research/exp_172_root_cause.md` |
| `unit_gates` + CLI parity | **`279 PASS`** (`265` verify + `14` block), **`12/12`** CLI parity (`v1` + `v2`) | `.research/wave8_mma_report.md` |
| Serve 8-slot (`--model both --max-seq 8192`), tools, pool, swarm E2E | **`PASS`** | `.research/wave8_mma_report.md` |

<sub>**Parity note:** `B=1` Base vs `+MTP` is `64/64` exact at every position, and `B=4`/`B=8` slot-0 outputs match `mlx_vlm` base `64/64` at every measured position. At `pos=2048`, the scalar `B=1` path differs from MLX/`B=4`/`B=8` by one deterministic near-tie token at generated index 58 (`248045` vs `248046`, `58/64` prefix), reproducible identically across `v1`/`v2` base and `+MTP`.</sub>

## Quickstart

### Prerequisites

- **Apple Silicon (`arm64`)** and macOS. Metal 4.0 MPP tensor ops require **macOS 26+**; the Metal 4.1 narrow `int2b_format` `M=8` decode path requires **macOS 27+ / Metal 4.1** on an M5-family GPU and falls back cleanly to exact scalar `M=8` GEMV if unavailable.
- **Xcode Command Line Tools** and **CMake**. Zero external runtime dependencies (Python stdlib only for harnesses; conversion scripts require `numpy` + `safetensors`).

### Build & Verify

```bash
./scripts/quiet_build.sh              # Release build; prints BUILD_OK (or cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4)
./build/ternary_bench --verify-only   # 265 verification checks PASS
./build/ternary_block_bench           # 14 block checks PASS
```

### Convert Models

```bash
# BQ35 v1 (default BQ350001, 2-bit g128) + BM2 MTP draft head
python3 scripts/convert_bonsai2.py     --model-dir <hf-snapshot> --out models/bonsai-2.5-27b.bq35
python3 scripts/convert_bonsai2_mtp.py --mtp-file <hf-snapshot>/mtp/mtp-v2-head.safetensors \
  --out models/bonsai-2.5-27b-mtp.bm2

# Optional v2 BQ350002 Base-243 (1.75 bpw, 5.94 GB; CPU-only, no re-download)
./build/bq35_to_v2 models/bonsai-2.5-27b.bq35 models/bonsai-2.5-27b-v2.bq35
```

### Run CLI

```bash
# B=1 + Adaptive MTP K∈{1,2} (--draft-k 0); substitute bonsai-2.5-27b.bq35 for v1
./build/bonsai2_llm --model models/bonsai-2.5-27b-v2.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 --draft-k 0 \
  --prompt-ids "760,6511,314,9338,369" --max-new 64 --max-seq 2048 --temp 0

# B=4 + Batched K=1 MTP (default auto-gate ON; spec lines: "<ids> <max_new> <join> <leave>")
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --batch-spec batch4.txt --batch-slots 4 --max-seq 4096 --prefill-chunk 512 --temp 0 \
  --draft-k 1 --batch-mtp

# B=8 narrow int2b_format MPP batched decode (add --batch-exact-scalar for scalar fallback)
./build/bonsai2_llm --model models/bonsai-2.5-27b.bq35 \
  --batch-spec batch8.txt --batch-slots 8 --max-seq 8192 --prefill-chunk 512 --temp 0
```

### Serve (OpenAI-compatible HTTP/SSE)

```bash
TOKENIZER="<hf-snapshot>/tokenizer.json"

# 4×16K concurrent slots with batched K=1 MTP + forkable prefix pool
./build/bonsai2_llm --model models/bonsai-2.5-27b-v2.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 --tokenizer "$TOKENIZER" \
  --batch-decode --batch-mtp --slots 4 --prefix-pool 4 --prefix-pool-mb 2048 \
  --serve 8080 --max-seq 16384 --max-new 512

# 8×8K concurrent slots (5..8 active slots use plain batched decode; 8 uses narrow MPP M=8)
./build/bonsai2_llm --model models/bonsai-2.5-27b-v2.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 --tokenizer "$TOKENIZER" \
  --batch-decode --batch-mtp --slots 8 --prefix-pool 4 --prefix-pool-mb 2048 \
  --serve 8080 --max-seq 8192 --max-new 512
# Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream true/false; tools/tool_calls)
```

<details>
<summary><strong>Advanced Flags, Environment Overrides, Scaling Ladder &amp; Repo Layout</strong></summary>

#### Flags & environment overrides

- `--prefill-chunk N` — chunk size for prefill (`0` disables chunking; `512` common; default auto `1024` for `M > 1024` multiples of 256).
- `--prefill-fp16` — force FP16 OTF MPP prefill (**v1 `BQ350001` only**; v2 requires W8A8).
- `--save-prefix prefix.b2pfx` / `--load-prefix prefix.b2pfx` — fingerprinted prefix snapshots (`B2PFX002`, no `--mtp`).
- `--batch-exact-scalar` / `BONSAI2_BATCH_EXACT_SCALAR=1` — disable narrow `int2b_format` MPP and use the literal Wave-7 scalar `M=2..8` path.
- Batched-MTP gate overrides (precedence: explicit B list > per-B minpos > global minpos > auto table): `BONSAI2_BATCH_MTP_B="2,3,4"`, `BONSAI2_BATCH_MTP_MINPOS_B2`, `BONSAI2_BATCH_MTP_MINPOS_B3`, `BONSAI2_BATCH_MTP_MINPOS_B4`, `BONSAI2_BATCH_MTP_MINPOS`.
- Debug / regression toggles: `BONSAI_POISON_BUFFERS=1` (allocation-time NaN poison of scratch buffers + `K_cache`); `BONSAI_SIMULATE_CONV_RACE=1` with `BONSAI_SIM_RACE_LAYER=<i>` and `BONSAI_SIM_RACE_SLOT=<s>` (deterministic replay of the pre-fix `exp_172` conv race; off by default).

#### W8A8 prefill fidelity summary

Default OTF W8A8 prefill is approximate vs `--prefill-fp16`: across 10 diverse prompts (203–4096 tokens), final-token logit NRMSE is `0.48–3.27%`, max-abs `0.09–1.45`, cosine `0.99947–0.99999`, top-1 `10/10`, top-5 `8/10`, and 32-token greedy exact `8/10` (`261/320`; divergences at token 2 on `math_reasoning` and `long_4096_outlier_mix`). `--prefill-fp16` runs at `~480/467/435 tok/s` at `pp512/2K/4K` vs `~675/649/606` default (`1.39–1.42×` slower; v1 only).

#### Scaling Ladder (`1B → 27B`, Apple M5 Pro)

| Model | Engine & Format | Active Weights + `lm_head` | Disk | Load | Decode (GPU / Wall) | Prefill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Falcon-E-1B-Instruct` | `ternary_llm` (`base243` + `q4`) | `1.14 + 0.03 GB` | `1.86 GB` | `1.97 s` | `423.6 / 422.6 tok/s` | `5,641–6,649 tok/s` |
| `Ternary-Bonsai-1.7B` | `ternary_llm` (`g128 NOSX`) | `0.37 + 0.08 GB` | `457 MB` | `0.18 s` | `401.3 / 399.0 tok/s` | `6,293 tok/s` |
| `BitNet-b1.58-2B-4T` | `ternary_llm` (`base243` + `q4`) | `1.49 + 0.16 GB` | `2.60 GB` | `3.07 s` | `324.2 / 323.5 tok/s` | `5,050 tok/s` (`pp1024`) |
| `Ternary-Bonsai-4B` | `ternary_llm` (`g128 NOSX`) | `0.97 + 0.10 GB` | `1.07 GB` | `0.22 s` | `198.5 / 198.1 tok/s` | `2,297 tok/s` |
| `Ternary-Bonsai-2-4B` | `bonsai2_llm` (`had=512`) | `0.95 + 0.17 GB` | `1.13 GB` | `0.21 s` | `151.6 / 151.4 tok/s` | `1,952 tok/s` |
| `Ternary-Bonsai-8B` | `ternary_llm` (`g128 NOSX`) | `1.85 + 0.17 GB` | `2.18 GB` | `0.43 s` | `114.8 / 114.7 tok/s` | `1,362 tok/s` |
| `Bonsai-8B` + `1.7B→8B` SpecDec `K=2` | `ternary_llm` (64/64 exact) | `+ 1.7B draft` | `+ 457 MB` | — | `126.8 / 122.8 tok/s` | — |
| `Ternary-Bonsai-2.5-27B` | `bonsai2_llm` (`had=1024`, v1) | `6.46 + 0.34 GB` | `7.20 GB` | `1.26 s` | `32.8 / 32.7 tok/s` | `383.5 tok/s` |
| `2.5-27B + MTP v2` | + Q4 `g32` draft head | `+ 0.27 GB` | `+ 266 MB` | `1.39 s` | `51.5–57.5 / 50.4–56.3 tok/s` | `TTFT(34): 217.5 ms` |

Community one-command benchmark (`./scripts/bench_my_mac.sh`, bash 3.2+, zero Python required; JSON written to `${TMPDIR:-/tmp}/ternary_bench_result.json`):

| Chip | GPU Cores | Memory | macOS | `pp512` | `pp2048` | `pp4096` | `pos2048` Base GPU/Wall | `pos2048` Adaptive MTP | `1.7B→8B` SpecDec-k2 | Peak RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple M5 Pro | 20 | 48 GB | 27.2.1 | 673.4 | 646.9 | 606.8 | `31.1 / 31.1` | `58.9 / 57.8` | `126.7 / 122.4` | `7.63 GB` |

Short-prompt (`64–96` tok, `temp=0`) LOCT comparison on the same Apple M5 Pro: `Bonsai-1.7B` `401.3/399.0` vs MLX `338.7` (`1.18×`), `4B` `198.5/198.1` vs `171.9` (`1.15×`), `8B` `114.8/114.7` vs `105.0` (`1.09×`), `2-4B` `151.6/151.4` vs `117.8` (`1.29×`); `Falcon-E-1B` vs `llama.cpp` Metal: `423.6/422.6` vs `Q4_K_M 196.2` (`2.15×`) / `Q2_K 257.0` (`1.64×`).

#### Repository layout

```text
CMakeLists.txt             # Release build (runtime Metal library compilation)
include/ternary/           # packers, dual-linear, transformer block headers, virtual_kv.hpp
src/
  bonsai2_main.mm          # bonsai2_llm (BQ35 v1/v2, MTP, W8A8/FP16 prefill, B=2..16, --serve, --async-reasoning)
  async_reasoning.hpp      # AsyncReasoning runtime (Thinker/Writer, ModeChk, injection, MTP+DMTP)
  async_oracle.hpp         # full-model VirtualKV parity & mid-prefix injection oracles
  batch_decode.hpp         # hybrid multi-slot scheduler (adaptive prefill chunks + solo/batch decode)
  bonsai2_mtp.hpp          # BM2MTP01 Q4 g32 draft head + tail-only MTP prefill
  convert_bq35_v2.cpp      # bq35_to_v2: BQ350001 -> BQ350002 Base-243 converter
  llm_main.mm              # ternary_llm (LOCT v1/v2, SpecDec)
  bench_main.cpp / block_bench_main.cpp   # 279 verification checks
tests/                     # ctest suites: test_virtual_kv_parity, test_user_injection_parity
shaders/
  qwen35_ops.metal         # FWHT/NOSX, GDN, Split-KV + VirtualKV attention, M=1..16 GEMV, batched MTP
  qwen35_gdn_wy.metal      # C=32 3-kernel pure-TG Chunkwise WY MPP GDN prefill
  qwen35_mpp.metal         # Metal 4.0 OTF ternary -> INT8/FP16 matmul2d
  qwen35_mpp_narrow.metal  # Metal 4.1 int2b_format M=8/M=16 decode & fused lm_head argmax
scripts/
  convert_bonsai2.py / convert_bonsai2_mtp.py / convert_bonsai.py / convert_bitnet.py
  async_live_demo.py / bench_async_reasoning.py / record_async_demo.py
  bench_vs_mlx_final.py    # Release Closure interleaved MLX A/B + serve concurrency
  bench_my_mac.sh          # one-command community benchmark
  test_wave8_batched.py / test_batch_mtp.py / test_serve_slots8.py / test_swarm_e2e.py
  generate_readme_charts.py
docs/ASYNC_REASONING_DESIGN.md
docs/assets/               # light/dark README charts
media/                     # AsyncReasoning 1080p60 real-time demo MP4 + GIF
```

Detailed reports: [`.research/FINAL_BENCH_VS_MLX.md`](.research/FINAL_BENCH_VS_MLX.md) · [`.research/wave8_mma_report.md`](.research/wave8_mma_report.md) · [`.research/exp_172_root_cause.md`](.research/exp_172_root_cause.md) · [`.research/serve_batch_mtp_parity_fix.md`](.research/serve_batch_mtp_parity_fix.md).

</details>
