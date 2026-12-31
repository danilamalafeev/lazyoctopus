# AsyncReasoning Native Metal Design Specification (`bonsai2_llm`)

## Executive Summary

This document specifies the native C++20 + Metal 3.1 implementation of **AsyncReasoning** (`yandex-research/AsyncReasoning`) inside `bonsai2_llm` for hybrid **Qwen3.5** models (`bonsai-2-4b.bq35` and `bonsai-2.5-27b-v2.bq35`) on **Apple M5 Pro** (20 GPU cores, 48 GB Unified Memory, 289.30 GB/s measured DRAM ceiling).

AsyncReasoning decouples internal chain-of-thought (**Thinker**) from user-facing response generation (**Writer**) by running both streams concurrently in a single batched `B=2` forward pass over a shared, zero-copy virtual KV cache and an affine-composable Gated DeltaNet (GDN) state pool. Core engineering invariants:

- **Zero KV copies & zero per-step heap allocations:** a single physical KV pool stores unrotated (post-`k_norm`, pre-RoPE) keys and values; view switching and mid-prefix user injection adjust only fixed-size segment descriptors (`kv_bytes_copied() == 0`).
- **Exact hybrid GDN parity:** GDN layers compose non-contiguous logical blocks via exact rank-1 affine state operators (`S <- S @ A_k + B_k`), achieving 0 extra matmuls in `THINKER_ONLY`/`WRITER_ONLY` and 1 matmul in `THINKER_AND_WRITER`.
- **Zero overhead when disabled:** `--async-reasoning` is strictly opt-in; default `bonsai2_llm` decode/prefill allocates 0 extra bytes and preserves bit-exact greedy parity.

---

## 1. Upstream `yandex-research/AsyncReasoning` Protocol

This specification reconciles all four upstream branches: `main` (classic Qwen3), `async_input_runner` (mid-generation user inputs), `ar_on_gdn` (Qwen3.5 hybrid FullAttn + GDN), and `ar_on_gdn_async_inputs`.

### 1.1 Prompt Formatting (`--ar-prompt-style`)

| Style | Flag | Block | Exact Prefix / Template | Starter Token(s) |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5 Hybrid** *(default)* | `qwen35` | `input_prompt` | `<\|im_start\|>user\n{problem}` *(no trailing `\n`)* | — |
| | | `thinker_output_prefix` | `<\|im_end\|>\n<\|im_start\|>assistant\n<think>` | `"\n"` |
| | | `writer_output_prefix` | `\n</think>` | `"\n\n"` |
| **Classic Qwen3** (`main`) | `classic` | `input_prompt` | `<\|im_start\|>user\n{problem}\n` *(trailing `\n`)* | — |
| | | `thinker_output_prefix` | `<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n` | `"\n\n"` |
| | | `writer_output_prefix` | ` ... [SYSTEM: thoughts will continue here]\n</think>\n` | `"\n\n"` |

**Why `qwen35` token boundaries are critical:**
1. Omitting the trailing `\n` in `input_prompt` ensures `input_prompt + thinker_output_prefix` matches `tokenizer.apply_chat_template` on the exact BPE boundary (`...{problem}<|im_end|>\n<|im_start|>assistant\n<think>`).
2. Seeding Thinker with starter token `"\n"` gives the first decode step `<think>\n`. In contrast, the classic `"\n\n"` after `<think>\n` produces `<think>\n\n\n`, which causes Qwen3.5 to emit `</think>` immediately at `p ~ 0.999` (empty-think-block collapse).
3. Seeding Writer with `\n</think>` + `"\n\n"` matches Qwen3.5's `enable_thinking=False` template ending `</think>\n\n`, avoiding unnatural mid-sentence restarts.

### 1.2 Zero-Shot Mode-Switching Prompts

Mode switching queries the same model weights in zero-shot fashion over the virtual concatenation `[ModePrompt, UserInput, Thinker, Writer, ModeQuestion]`:

- **Default `yes/no` style** (`ar_on_gdn/async_reasoning/prompting.py`, `--ar-mode-style yesno`):
  - `mode_switching_prompt`: instructs the model to judge whether the current partial thoughts contain enough new verified progress to continue writing the user-facing response right now without hallucinating or stalling, answering strictly `"yes"` or `"no"`.
  - `mode_switching_question`: asks whether the assistant should continue writing the response now, and **must end with** `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`. The pre-filled empty think block forces Qwen3.5 to emit the decision token directly instead of opening a new `<think>` block at `p = 1.0`.
- **Sweep D `write/think` option** (`demo_qwen35_27b.ipynb`, `--ar-mode-style writethink`):
  - Same empty-think-block suffix `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`, but contrasts `"write"` vs `"think"` token-variant sets (and optional threshold sweep) for finer Thinker/Writer pacing on 27B.

### 1.3 Forbidden Token Masks

Before sampling or argmax, forbidden token logits are penalized in-place by `logit[id] -= 100.0f`:

- **`system_tokens`**: dynamically collected at tokenizer load as every vocab token whose decoded UTF-8 surface ends with `"SYSTEM"` or `"SYSTEM:"` (covering `_SYSTEM`, `ĠSYSTEM`, `SYSTEM`, `.SYSTEM`, and colon variants). Prevents the model from echoing internal `[SYSTEM: ...]` markers.
- **`writer_forbidden`**: `</think>` (`248069`), `<|im_start|>` (`248045`), `<|endoftext|>` (`248044`), plus all `system_tokens`.
- **`thinker_forbidden`**: `<|im_start|>` (`248045`), `<|im_end|>` (`248046`), `<|endoftext|>` (`248044`), plus all `system_tokens`. Note that `</think>` (`248069`) is **explicitly allowed** for Thinker so it can cleanly signal completion and trigger the `WRITER_ONLY` transition.

### 1.4 3-State Machine & Mode-Switching Logit Rule

The generation controller executes a deterministic 3-state machine:

```mermaid
stateDiagram-v2
    [*] --> THINKER_ONLY
    THINKER_ONLY --> THINKER_AND_WRITER: ModeSwitch yes_score > no_score + thresh
    THINKER_AND_WRITER --> THINKER_ONLY: is_end_of_step(writer) OR ModeSwitch <= thresh
    THINKER_ONLY --> WRITER_ONLY: thinker_last == </think>
    THINKER_AND_WRITER --> WRITER_ONLY: thinker_last == </think>
    WRITER_ONLY --> [*]: writer_last == EOS / <|im_end|>
```

Per-step transition logic (exact upstream order):
1. **Decode step:**
   - `THINKER_ONLY`: single-worker `B=1` forward on Thinker view `[P, U, T]`; append sampled token to `T`.
   - `THINKER_AND_WRITER`: batched `B=2` forward with worker 0 on `[P, U, T]` and worker 1 on `[P, U, T, W]`; append to `T` and `W` simultaneously.
   - `WRITER_ONLY`: single-worker `B=1` forward on Writer view `[P, U, T, W]`; append to `W` until `<|im_end|>` / `<|endoftext|>` or max tokens.
2. **Writer paragraph pause:** if `state == THINKER_AND_WRITER` and `is_end_of_step(writer_tokens)` is true (last 2 decoded tokens end with `"\n\n"`), pause writer immediately (`state = THINKER_ONLY`).
3. **Thinker completion:** if `state != WRITER_ONLY` and `thinker_last == </think>` (`248069`), transition permanently to `state = WRITER_ONLY`.
4. **Periodic / boundary mode switch:** if `state != WRITER_ONLY` and `((step + 1) % 20 == 0 || is_end_of_step(thinker_tokens))`:
   - Clear the reusable `ModeQuestion` scratch block (`MQ`).
   - Run prefill/forward over `[MP, U, T, W, MQ]` and take the final-position logits.
   - Compute log-sum-exp scores in FP32 (Bonsai-2 / 2.5 tokenizer IDs):
     - `yes_score = logsumexp(logits[id])` for `id in {"yes": 9405, " yes": 9542, "Yes": 9175, " Yes": 7179}`
     - `no_score  = logsumexp(logits[id])` for `id in {"no": 2083, " no": 874, "No": 2665, " No": 2233}`
   - Set `state = (yes_score > no_score + thresh) ? THINKER_AND_WRITER : THINKER_ONLY` (default `thresh = 0.0f`).

### 1.5 Logical Blocks, Virtual Views, Live Demo & Eval Harness

All KV and GDN state is organized into **6 logical blocks**: `Prompt (P)`, `UserInput (U)`, `Thinker (T)`, `Writer (W)`, `ModePrompt (MP)`, and `ModeQuestion (MQ)`.

| Operation | Ordered Virtual Block View | Physical KV Copied |
| :--- | :--- | :--- |
| Thinker step | `[P, U, T]` | `0 B` |
| Writer step | `[P, U, T, W]` | `0 B` |
| Mode-Switch query | `[MP, U, T, W, MQ]` | `0 B` |
| Mid-prefix UserInput append | Prefill `U_new` on `[P, U]` -> `T`, `W` virtual positions shift by `+\|U_new\|` | `0 B` |
| Causal tail UserInput inject | Prefill `U_new` appended directly to `T` (`[P, U, T, U_new]`) | `0 B` |

**Upstream runner & evaluation alignment (`live_demo.py`, `evals/math-500.py`):**
- `live_demo.py` renders dual-pane streaming output (Thinker internal thoughts vs Writer response) with non-blocking asynchronous user input injection into `U` (mid-prefix) or `T` (tail).
- `evals/math-500.py` wraps each problem with `"Please reason step by step, and put your final answer within \\boxed{}."` and extracts the canonical answer via brace-balanced `find_last_valid_expression` (scanning backwards for the last well-formed `\boxed{...}` handling arbitrary nested `{...}` braces) while tracking time-to-first-writer-token (TTFT-W), writer wait latency, and total wall time.

---

## 2. Native Apple Metal C++20 Design in `bonsai2_llm`

### 2.1 Target Qwen3.5 Hybrid Models (Apple M5 Pro, 48 GB Unified Memory)

| Parameter | `bonsai-2-4b.bq35` | `bonsai-2.5-27b-v2.bq35` |
| :--- | :---: | :---: |
| Total Layers (`GDN + FullAttn`) | `32` (`24 GDN + 8 FullAttn`) | `64` (`48 GDN + 16 FullAttn`) |
| Hidden Dim `D` | `2560` | `5120` |
| FullAttn Heads `nh` / KV Heads `nkv` | `16` / `4` (`kv_group = 4`) | `24` / `4` (`kv_group = 6`) |
| FullAttn Head Dim `hd` / Partial RoPE `rotary_dim` | `256` / `64` (`theta = 1e7`) | `256` / `64` (`theta = 1e7`) |
| GDN Value Heads `nv` / Key-Value Dims `dk = dv` | `32` / `128` | `48` / `128` |
| Vocab Size | `248320` | `248320` |
| Single-Forward DRAM Floor (`M=1`, 289.30 GB/s) | — | `~24.5 ms` (`~7.1 GB/step`) |

Because `THINKER_AND_WRITER` runs `B=2` in a single forward pass, both Thinker and Writer amortize the `~7.1 GB` weight read on `2.5-27B`, achieving near-2x token throughput vs running two separate `M=1` forwards.

### 2.2 Zero-Copy `VirtualKVPool`, `LogicalKVBlock`, and `VirtualKVViewDesc`

Implemented in `include/ternary/virtual_kv.hpp` (namespace `tme`):

- **Single shared physical pool per FullAttn layer:** `K_pool[pool_cap, nkv, 256]` and `V_pool[pool_cap, nkv, 256]` in FP16.
- **Unrotated Key invariant:** `K_pool` stores **post-`k_norm`, pre-RoPE** keys. Because RoPE is deferred to the attention dot product using each segment's virtual position offset, reordering or shifting blocks (e.g., mid-prefix user injection shifting `T` and `W` by `+|U|`, or swapping `P` for `MP` during mode switching) requires **zero bytes of KV copied** and **zero key re-materialization**.
- **Bump-allocated 64-token pages (`kVirtualKVPageTokens = 64`):** `VirtualKVPool::alloc_for_block` allocates contiguous physical runs using 3 zero-alloc paths: (1) append inside the tail span's reserved `cap`, (2) extend in place when the tail sits at the bump frontier, or (3) bump-allocate a new 64-token page. `MQ` uses `init_scratch_block` for a reusable fixed physical scratch region (`clear_keep_scratch()` resets `len = 0` without advancing `bump_`).
- **Fixed-size zero-alloc descriptors:**
  - `VirtualKVSegment` (16 B, `alignas(16)`): `{uint32_t phys_start, len, virtual_pos_offset, pad}`.
  - `VirtualKVViewDesc` (2064 B, `alignas(16)`): `{uint32_t num_segs, total_len, query_vpos_base, write_phys_base; VirtualKVSegment segs[128];}`. Adjacent spans that are contiguous in both physical and virtual coordinates are coalesced automatically by `VirtualKVPool::build_view`.
  - `Q35VirtualAttnParams` (48 B): `{M, nh, nkv, hd, rotary_dim, pool_cap, is_multi_worker, nsplits, eps, theta, scale, pad2}`.
- **Shared `MTLBuffer` upload (bypassing Metal's 4096 B `setBytes` cap):** 2 active worker views (`kMaxAsyncWorkers = 2`, Thinker=0 and Writer=1) occupy `2 * 2064 = 4128 B`, which exceeds Metal's 4096 B `setBytes` limit. The host writes `VirtualKVViewDesc[2]` directly into a pre-allocated 4128 B `MTLResourceStorageModeShared` buffer bound via `setBuffer`, incurring 0 heap allocations and 0 staging copies per step.

### 2.3 Metal 3.1 Virtual-KV Attention Shaders (`shaders/qwen35_ops.metal`)

Three Metal 3.1 kernels are appended to `shaders/qwen35_ops.metal` (keeping the existing contiguous `qwen35_full_attn` path completely untouched when `--async-reasoning` is off):

1. **`qwen35_vkv_prep`** *(Q/K RMSNorm + Q partial RoPE + unrotated K/V store)*:
   - Applies per-head RMSNorm to `Q` and `K`.
   - Applies partial RoPE (`rotary_dim = 64`) to `Q` at `vpos = view[w].query_vpos_base + tok_idx`.
   - Stores **unrotated** `K` and `V` directly into `K_pool[write_phys_base + tok_idx]` and `V_pool[write_phys_base + tok_idx]` (guarded by `write_phys_base != kInvalidPhysPos` for read-only probes).
2. **`qwen35_vkv_attn`** *(single-pass virtual-KV FlashAttention for short/medium contexts & prefill)*:
   - Iterates `seg = 0 .. view.num_segs - 1`, `loc = 0 .. seg.len - 1`, reading `K_pool[seg.phys_start + loc]` and `V_pool[seg.phys_start + loc]` with causal mask `vpos <= q_vpos` where `vpos = seg.virtual_pos_offset + loc`.
   - **On-the-fly partial RoPE (`rotary_dim = 64`) to 0 ULP:** Each SIMD lane `tid in [0, 31]` holds 8 elements of `hd = 256` (`half4` pair). For lanes `tid < 16` covering the rotary 64 dims (`half_rot = 32`), the partner half `(i, i + 32)` resides at `tid ^ 8u`. Using uniform `simd_shuffle_xor(k0, 8u)` (safe because all 32 lanes execute it uniformly) with precomputed `inv_freq[4]` registers, rotated `k` is rounded back through `half4` before the Q·K dot product, matching contiguous `qwen35_full_attn` (which stores FP16-rounded rotated K) to **0 ULP**.
3. **`qwen35_vkv_split_stage1`** *(head-group Split-KV Flash-Decoding for long decode)*:
   - Dispatches `kv_group * 32` threads per threadgroup (`4 * 32 = 128` on 4B; `6 * 32 = 192` on 27B), sharing each unrotated `K`/`V` load across all `kv_group` query heads within the same KV head and splitting the virtual sequence `[0, total_len)` into `nsplits = 32` chunks.
   - Emits per-split partial outputs and `(max, sumexp)` stats directly into the existing `qwen35_split_kv_reduce_s32` reduction kernel.
   - Follows the M5 Pro `NR=1` occupancy tuning established in `zaya-metal/docs/OPT_LOG.md` (avoiding register spilling from `NR >= 2` across 20 GPU cores).

### 2.4 Hybrid Qwen3.5 GDN Affine Composition in Metal

FullAttn layers allow arbitrary virtual block reordering via unrotated K + on-the-fly RoPE, whereas **Gated DeltaNet (GDN)** layers maintain a recurrent matrix state $S \in \mathbb{R}^{d_v \times d_k}$ (`128 x 128` per head, FP32) and a depthwise `conv1d` tail (`k = 4`, last 3 tokens). Because each single-token GDN step is an **exact affine map** on $S$, any contiguous block $b$ of tokens can be summarized as a single affine operator $(A_b, B_b)$ independent of the prefix state:

$$S_t = g_t S_{t-1} + \beta_t \bigl(v_t - g_t S_{t-1} k_t\bigr) k_t^\top = S_{t-1} \underbrace{g_t \bigl(I - \beta_t k_t k_t^\top\bigr)}_{A_t} + \underbrace{\beta_t v_t k_t^\top}_{B_t}$$

Composing tokens $t = 1 \dots L$ left-to-right yields the exact block operator $(A_b, B_b)$:

$$A_{\text{acc}} \leftarrow A_{\text{acc}} \, A_t = g_t \bigl(A_{\text{acc}} - \beta_t (A_{\text{acc}} k_t) k_t^\top\bigr), \qquad B_{\text{acc}} \leftarrow B_{\text{acc}} \, A_t + B_t = g_t \bigl(B_{\text{acc}} - \beta_t (B_{\text{acc}} k_t) k_t^\top\bigr) + \beta_t v_t k_t^\top$$

Applying block $b$ onto any incoming prefix state $S_{\text{in}}$ is then a single `128x128` GEMM + add per head:

$$S_{\text{out}} = S_{\text{in}} \, A_b + B_b$$

**Three Metal kernels (FP32 state/operator accumulation):**
- `gdn_affine_init_q35`: initializes `(A, B) = (I_128, 0_128)` per `(layer, head)`.
- `gdn_affine_accum_q35`: fuses rank-1 left-to-right update of `(A, B)` from `(k_t, v_t, g_t, beta_t)` for each appended token in `T` (or `U_new`), costing only two matrix-vector products `A k_t` and `B k_t` per token (no `128x128` matmul).
- `gdn_affine_apply_q35`: computes `S_dst = S_src @ A_b + B_b` in tiled `simdgroup_matrix` FP32/TF32-exact form (one `128x128` matmul per head per GDN layer).

**9-slot `conv_pool` / `ssm_pool` layout per GDN layer & execution fast paths:**

| Slot | Role | Maintained By |
| :---: | :--- | :--- |
| `0` | `S_P` (after `Prompt`) | Prefill once |
| `1` | `S_PU` (after `[P, U]`) | Updated on `U` append |
| `2` | `S_PUT` (Thinker live state `[P, U, T]`) | Direct 1-token GDN step |
| `3` | `S_PUTW` (Writer live state `[P, U, T, W]`) | Direct step or affine compose |
| `4` | `S_MP` (after `ModePrompt`) | Prefill once |
| `5` | `S_MPU` (after `[MP, U]`) | Composed when `U` version advances |
| `6` | `S_MPUT` (after `[MP, U, T]`) | Composed via `S_MPU @ A_T + B_T` |
| `7` | `S_MPUTW` (after `[MP, U, T, W]`) | Composed via `S_MPUT @ A_W + B_W` |
| `8` | `S_MQ` (scratch for `ModeQuestion` probe) | Copied from slot 7 + `MQ` prefill |

- **0-matmul fast path (`THINKER_ONLY` & `WRITER_ONLY`):**
  - In `THINKER_ONLY`, Thinker advances slot `2` (`S_PUT`) directly with standard 1-token GDN and incrementally updates `(A_T, B_T)` via rank-1 `gdn_affine_accum_q35` (**0 matmuls**).
  - In `WRITER_ONLY`, `T` is frozen; Writer advances slot `3` (`S_PUTW`) directly with standard 1-token GDN (**0 matmuls**).
- **1-matmul Writer composition (`THINKER_AND_WRITER`):**
  - Thinker appends 1 token to `T` (updating slot `2` and `(A_T, B_T)`). Writer cannot simply continue from its stale pre-thinker-step `S_PUTW` because `T` grew between `U` and `W`; instead, `gdn_affine_apply_q35` recomposes `S_PUTW = S_PUT @ A_W + B_W` (**1 matmul** per GDN layer) before Writer's 1-token GDN step updates both `S_PUTW` and `(A_W, B_W)`.
  - At mode-switch boundaries, `S_MPUTW` is composed lazily using block `version` tags (`LogicalKVBlock::version`), touching only blocks whose version changed since the last check.
- **Memory footprint (allocated only when `--async-reasoning` is enabled; `0 B` otherwise):**
  - Per GDN layer: 9 SSM slots (`9 * nv * 128 * 128 * 4 B`) + 3 affine `(A, B)` pairs (`T`, `W`, `U_delta`: `6 * nv * 128 * 128 * 4 B`) + 9 conv states (`9 * 3 * conv_dim * 4 B`).
  - **Totals:** `~450 MB` on `bonsai-2-4b.bq35` (24 GDN layers, `nv = 32`) and `~1.35 GB` on `bonsai-2.5-27b-v2.bq35` (48 GDN layers, `nv = 48`) — comfortably within Apple M5 Pro's 48 GB unified memory.

---

## 3. Uncheatable Correctness Oracle & Mid-Prefix Staleness Analysis

Correctness is enforced by two dedicated test suites that cannot be gamed by synthetic mocks or contiguous shortcuts.

### 3.1 `test_virtual_kv_parity`

1. **Kernel-level arbitrary-permutation oracle (`qwen35_vkv_prep` + `qwen35_vkv_attn` + `qwen35_vkv_split_stage1`):**
   - Uses `VirtualKVPool::place_block_at` to scatter logical blocks across scrambled, non-monotonic, multi-segment physical slots (including 1-token fragments and reverse physical ordering).
   - Compares outputs against the contiguous `qwen35_full_attn` + `qwen35_split_kv_reduce_s32` baseline evaluated on the exact flattened token sequence.
   - Asserts `max_abs_diff < 1e-3` (with `half4` RoPE rounding matching single-pass contiguous attention to 0 ULP) and `pool.kv_bytes_copied() == 0`.
2. **Full 32-layer `bonsai-2-4b.bq35` exact-linear oracle:**
   - Runs a full Thinker + Writer + Mode-Switch sequence through the virtual-KV + GDN affine engine and independently re-runs the exact flattened virtual views `[P, U, T]`, `[P, U, T, W]`, and `[MP, U, T, W, MQ]` from scratch on the unmodified contiguous linear path.
   - Asserts `max_abs_logit_diff < 1e-3` and **100% greedy token match** across every Thinker, Writer, and Mode-Switch step, while verifying `pool.kv_bytes_copied() == 0`.

### 3.2 `test_user_injection_parity` & Deep-Layer `V` Staleness

Two injection semantics are supported and explicitly distinguished in testing:

1. **Causal tail injection (`[P, U, T, U_new]`):**
   - `U_new` is appended after all existing tokens of `T`. Every preceding token in `[P, U, T]` has identical causal past before and after injection, so both FullAttn KV and GDN state `(S_PUT, A_T, B_T)` match a fresh linear prefill of `[P, U, T, U_new]` to **`< 1e-3` max abs logit diff** and **100% greedy token parity**.
2. **Mid-prefix insertion (`[P, U]` append shifting `T` & `W` by `+|U_new|`):**
   - Matches upstream `async_kv_insert.py` (`async_input_runner` / `ar_on_gdn_async_inputs`).
   - `U_new` is prefilled against `[P, U]`, and `VirtualKVPool::build_view` shifts `virtual_pos_offset` of `T` and `W` by `+|U_new|` with `0 B` KV copied; in GDN layers, `S_PUT` is recomposed from `S_PU_new @ A_T + B_T`.
   - **Mathematical explanation of deep-layer `V` staleness:**
     - **Layer 0 (input embeddings):** token hidden states $h^{(0)}_i$ depend solely on token ID $x_i$, so layer-0 unrotated `K` and `V` for `T` and `W` remain **exact** after shifting their virtual positions by `+|U_new|`. On-the-fly RoPE restores exact relative positions $(q_{\text{vpos}} - k_{\text{vpos}})$ across the inserted span `U_new`.
     - **Layers $\ell \ge 1$:** the cached hidden states $h^{(\ell)}_j$ (and thus cached $K^{(\ell)}_j, V^{(\ell)}_j$ and GDN $(k_j, v_j)$) for already-generated tokens $j \in T \cup W$ were originally computed by attending only to `[P, U]` (without seeing `U_new`). Re-indexing their virtual positions without re-prefilling `T` and `W` preserves exact positional geometry for **newly generated tokens** attending back over `[P, U, U_new, T, W]`, while avoiding $O(|T| + |W|)$ recomputation; however, existing deep-layer $K^{(\ell)}_j, V^{(\ell)}_j$ for $j \in T \cup W$ remain conditioned on the pre-injection prefix (**deep-layer V staleness**).
   - Consequently, `test_user_injection_parity` enforces:
     - **Exact `< 1e-3` parity** against the linear oracle for causal tail injection AND for layer-0 KV / positional geometry on mid-prefix insertion;
     - **Exact parity against the upstream stale-KV reference oracle** (re-evaluating only `U_new` and shifting `T`/`W` RoPE positions) for full multi-layer mid-prefix insertion, confirming zero divergence from upstream `async_kv_insert.py`.

---

## 4. CLI Flags, NDJSON `--ar-events` Schema, and HTTP `--serve` API

### 4.1 CLI Flags (`bonsai2_llm`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--async-reasoning` | `false` | Enable AsyncReasoning engine (allocates VirtualKVPool + 9-slot GDN affine state). |
| `--ar-prompt-style <style>` | `qwen35` | Prompt template variant: `qwen35` (hybrid default) or `classic` (`main` Qwen3). |
| `--ar-mode-style <style>` | `yesno` | Mode-switching decision head: `yesno` (`ar_on_gdn` default) or `writethink` (Sweep D). |
| `--ar-mode-thresh <float>` | `0.0` | Decision margin: enter/keep `THINKER_AND_WRITER` iff `yes_score > no_score + thresh`. |
| `--ar-mode-interval <int>` | `20` | Periodic mode-switch cadence (`(step + 1) % interval == 0 \|\| is_end_of_step(thinker)`). |
| `--ar-inject-mode <mode>` | `mid_prefix` | User input placement: `mid_prefix` (append to `U`, shift `T`/`W`) or `tail` (append to `T`). |
| `--ar-events <path\|->` | *(off)* | Emit structured NDJSON event stream to file or stdout (`-`). |
| `--ar-math500-wrap` | `false` | Append `"Please reason step by step, and put your final answer within \\boxed{}."`. |

### 4.2 NDJSON `--ar-events` Schema

Each line is a self-contained JSON object with a monotonically increasing `step` and wall-clock `ts_ms`:

```json
{"event":"state","step":0,"ts_ms":12.4,"from":"INIT","to":"THINKER_ONLY","reason":"start"}
{"event":"token","step":1,"ts_ms":38.1,"stream":"thinker","token_id":198,"text":"\n","vpos":42}
{"event":"mode_switch","step":20,"ts_ms":512.7,"style":"yesno","yes_score":-0.31,"no_score":-1.84,"thresh":0.0,"decision":"THINKER_AND_WRITER"}
{"event":"token","step":21,"ts_ms":539.2,"stream":"thinker","token_id":323,"text":" and","vpos":62}
{"event":"token","step":21,"ts_ms":539.2,"stream":"writer","token_id":791,"text":"The","vpos":66}
{"event":"inject","step":28,"ts_ms":720.0,"mode":"mid_prefix","tokens_added":11,"t_vpos_shift":11,"kv_bytes_copied":0}
{"event":"summary","step":145,"ts_ms":3810.5,"thinker_tokens":112,"writer_tokens":98,"ttft_writer_ms":539.2,"kv_bytes_copied":0,"boxed_answer":"42"}
```

### 4.3 HTTP `--serve` Routes

When `bonsai2_llm --serve` is running, two routes expose live dual-stream AsyncReasoning:

1. **`POST /v1/async_reasoning/completions`**
   - Request JSON: `{"prompt": "...", "max_tokens": 1024, "stream": true, "prompt_style": "qwen35", "mode_style": "yesno", "mode_thresh": 0.0, "inject_mode": "mid_prefix"}`.
   - Returns a `session_id` in the `X-AR-Session-Id` header (and opening event) and streams Server-Sent Events (`text/event-stream`) carrying the same JSON event objects as `--ar-events` (`state`, `token` for `thinker`/`writer`, `mode_switch`, `inject`, `summary`), or a single aggregated JSON payload when `"stream": false`.
2. **`POST /v1/async_reasoning/inject`**
   - Request JSON: `{"session_id": "...", "text": "...", "mode": "mid_prefix" | "tail"}`.
   - Enqueues an asynchronous user message into the active session's lock-free ring buffer; the decode loop consumes it cleanly at the next step boundary, executes the zero-copy KV/GDN injection, emits an `inject` event on the SSE stream, and returns `202 Accepted` with `{"queued": true, "session_id": "..."}` (or `404` if the session has already finished).

### 4.4 Hard Invariants Checklist

- [ ] **Zero KV copy:** `VirtualKVPool::kv_bytes_copied() == 0` across all view switches, mode checks, and user injections.
- [ ] **Zero per-step heap allocation:** `VirtualKVViewDesc`, `LogicalKVBlock`, and shared 4128 B `MTLBuffer` are fixed-size and pre-allocated.
- [ ] **Single weight layout:** No Layout B weight duplication; reuses existing `2bit_g128` OTF unpack kernels.
- [ ] **Strict opt-in isolation:** Default `bonsai2_llm` allocates 0 extra bytes and maintains 100% bit-exact greedy parity when `--async-reasoning` is omitted.
