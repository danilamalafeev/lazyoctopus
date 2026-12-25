# Local 4-agent swarm on the Ternary Metal Engine server

This guide runs 4 concurrent OpenAI-compatible agents on **one Apple M5 Pro GPU** using the
multi-slot resident pool + hybrid scheduler of `build/bonsai2_llm --serve`:

- `--slots N` (4 here) = independent resident sequences (own FullAttn KV slice, GDN conv/SSM
  state, MTP head state) sharing one read-only weight buffer.
- **Hybrid decode**: 1 active decoding slot -> solo path (base M=1 pipelined decode, or
  Adaptive MTP `K in {1,2}` when `--mtp` is loaded); 2..4 active decoding slots -> **one
  batched M=B forward per token step** (Track-2 kernels; one token per slot, one weight-read
  pass). Joining prefills use branch-matched <=256-token slices interleaved with decode
  quanta so active SSE streams keep streaming.
- `--prefix-pool N` (in-RAM LRU, GPU-blit copy-on-fork): a primed shared prefix (KV + GDN +
  MTP head state) is forked into any slot in milliseconds, exact greedy parity preserved.
- `--tokenizer <tokenizer.json>`: Qwen3.5 ChatML template, OpenAI `tools` / `tool_calls`
  (streaming + non-stream), `stop`, `usage` and `X-Prefix-Reused` work on both the legacy
  single-slot path and the `--slots N` hybrid scheduler.

## Launch command

From the repo root (`models/` and `.research/` are symlinked into worktrees):

```bash
TOKENIZER="${TOKENIZER:-$(ls ~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B-mlx-2bit/snapshots/*/tokenizer.json | head -1)}"

./build/bonsai2_llm \
  --model models/bonsai-2.5-27b.bq35 \
  --mtp models/bonsai-2.5-27b-mtp.bm2 \
  --tokenizer "$TOKENIZER" \
  --slots 4 --prefix-pool 4 --prefix-pool-mb 2048 \
  --serve 8080 --max-seq 8192 --max-new 512
```

Notes:

- `--prefix-pool 4` (default) holds 4 entries. A 4-agent swarm that forks one shared prefix
  and then saves each agent's own conversation wants **5+ entries**; use `--prefix-pool 8`
  (the end-to-end test `scripts/test_swarm_e2e.py` launches with `--prefix-pool 8`) or
  `--prefix-pool 0` to disable snapshots. Hit entries (shared prefix forks) are protected
  from LRU eviction.
- `--slots N` defaults to 4 when the flag is given without a value (max 8). With `--mtp`
  loaded, solo (B=1) streams use Adaptive MTP; whenever 2..4 slots decode concurrently they
  run the exact batched M=B path. A stream that leaves a multi-slot batch and continues alone
  falls back to exact base M=1 greedy decode (MTP head state is only valid for the solo
  stream; exact target tokens are unchanged).
- No `--slots` / `--prefix-pool` keeps the legacy single-slot server path byte-compatible.
- v2 `BQ350002` model (Base-243): replace `--model` with the v2 `.bq35` file; `/health`
  reports `"model_format":"BQ350002"`, and `/v1/models` lists the model id `bonsai-2.5-27b`.
- Loopback-only (`127.0.0.1`) is enforced; do not expose the port publicly.

Useful endpoints:

```bash
curl -s http://127.0.0.1:8080/health
# {"status":"ok","model_id":"bonsai-2.5-27b","model_format":"BQ350001",
#  "total_slots":4,"active_slots":0,"free_slots":4,"prefix_pool_mode":"lru",
#  "prefix_cache_size":0,...,"sched_batched_steps":0,"sched_solo_steps":0,
#  "sched_batch_tokens":0,"sched_max_b":0,"sched_prefill_quanta":0}
curl -s http://127.0.0.1:8080/v1/models
```

`/health` scheduler counters (`sched_batched_steps`, `sched_solo_steps`,
`sched_batch_tokens`, `sched_max_b`, `sched_prefill_quanta`) are live telemetry for the
hybrid scheduler.

## OpenCode custom provider config

Merge this into `opencode.json` (project file or `~/.config/opencode/opencode.json`). The
model id is **`bonsai-2.5-27b`** (same id returned by `/v1/models`). Greedy decoding only:
`temperature`/`top_p` are accepted and ignored; streaming SSE + OpenAI function tools
(`tool_calls`) are supported.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "local-bonsai": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local Bonsai 2.5 27B (Metal)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local-no-key-required"
      },
      "models": {
        "bonsai-2.5-27b": {
          "name": "Bonsai 2.5 27B (local, greedy)",
          "tool_call": true,
          "reasoning": false,
          "attachment": false,
          "limit": { "context": 8192, "output": 512 }
        }
      }
    }
  }
}
```

Then select model `local-bonsai/bonsai-2.5-27b` in OpenCode. The server accepts (and
ignores) the `Authorization` header sent by the provider, and returns OpenAI-shaped
`chat.completion.chunk` SSE events (`delta.role`, `delta.content`, `delta.tool_calls`,
`finish_reason`, optional `usage`, and terminal `data: [DONE]`).

### Live curl verification (OpenCode-shaped tool-call request)

```bash
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer local-no-key-required' \
  -d '{
    "model": "bonsai-2.5-27b",
    "stream": true,
    "max_tokens": 128,
    "enable_thinking": false,
    "messages": [
      {"role": "system", "content": "You are a precise assistant. Call tools immediately when asked."},
      {"role": "user", "content": "What is the weather in Paris? Use get_weather."}
    ],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string", "description": "City name"}},
          "required": ["location"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

Expected: `HTTP/1.1 200 OK`, `Content-Type: text/event-stream`, SSE `delta.tool_calls`
fragments with `index`/`id`/`type`/`function.name`/`function.arguments` and
`finish_reason: "tool_calls"`, then `data: [DONE]`. Non-stream (`"stream": false`) returns
`choices[0].message.tool_calls` with `content: null` when there is no preamble.

## Verification and benchmarks

All GPU work goes through the single-GPU daemon (never run the binary by hand):

```bash
# Swarm E2E: Scenario A (saturated 4-way shared-prefix fork + 3 turns x 128 tok tool calls),
# Scenario B (staggered with 1.5-4.0s CPU pauses, dynamic B=1 MTP <-> B=2..4),
# Scenario C (kill 1/4 clients mid-stream), v2 smoke, OpenCode-shaped request.
python3 scripts/bench_submit.py --suite probe --worktree "$PWD" --agent w6_swarm_e2e \
  --probe-timeout 3600 --note "W6-T4 swarm E2E" \
  --probe-argv python3 --probe-argv scripts/test_swarm_e2e.py --probe-argv scenarios

# B=1 (MTP) vs B=2/3/4 (batched) decode benchmark table at pos 512/2048/4096/8192
python3 scripts/bench_submit.py --suite probe --worktree "$PWD" --agent w6_swarm_e2e \
  --probe-timeout 3600 --note "W6-T4 swarm bench" \
  --probe-argv python3 --probe-argv scripts/test_swarm_e2e.py --probe-argv bench

# Hybrid batched-parity, NIAH isolation, v2 12-suite parity, stepbench
bash scripts/test_batched_decode.sh all

# Multi-slot server regressions (v1+v2)
bash scripts/test_serve_multislot.sh
```

Limitations:

- Exact greedy parity is mandatory everywhere; there is no sampling path in the server
  (`temperature`/`top_p` are accepted but ignored).
- MTP speculation is active only for a solo decoding slot. After a stream participates in a
  batched 2..4-way decode step its MTP head state is stale and that stream continues on the
  exact base M=1 greedy path if it later becomes solo again (tokens unchanged; throughput is
  the base M=1 rate).
- Each slot's KV cache is sized for `--max-seq`; `--slots 4 --max-seq 16384` fits in ~9-10
  GiB RSS on a 48 GB M5 Pro (the 4 resident slices are contiguous slot-major buffers).
- No prefix-pool entry stores a partial mid-conversation rewind: snapshots are saved at
  completed-request prompt boundaries (full prompt token prefix), so fork reuse requires a
  request whose prompt strictly extends a stored prompt (or is identical).

## Measured results (Wave 6 Track 4, M5 Pro 20-core, 48 GB, macOS 27.2.1)

All numbers below were produced by daemon probe runs of `scripts/test_swarm_e2e.py`
(`--agent w6_swarm_e2e`), never by direct GPU binary execution.

### Swarm E2E scenarios (v1 `BQ350001`, `--mtp --tokenizer --slots 4 --prefix-pool 8`)

- **Scenario A — saturated 4-way parallel** (shared 2,839-token tools/system prefix primed
  with `/usr/bin/time -l` server, 4 concurrent SSE agents x 3 turns x 128 `max_tokens` with
  OpenAI tool calls and multi-turn tool results):
  - ALL 4 turn-1 forks `X-Prefix-Reused: 1`; fork TTFT **250 / 447 / 643 / 820 ms** (avg
    **540 ms**) vs prime full-prefill wall **3.75 s**. Multi-turn tool history extended the
    prefix (reuse=1 on all turns).
  - **4/4 agents x 3 turns exact greedy parity** vs sequential B=1 baseline (306 generated
    tokens), tool calls parsed with valid JSON arguments, OpenCode-shaped request 200 + SSE.
  - Per-agent throughput **10.2–10.8 tok/s**, aggregate **41.6 tok/s**; concurrent wall
    **7.4 s** vs sequential B=1 baseline **21.0 s**.
  - Max RSS (`/usr/bin/time -l`): **9.41 GiB** (4 slots, `--max-seq 8192`; legacy single-slot
    reference **8.46 GiB**). RSS drift over 20 extension turns: **0.1 MiB** range (9,309 MiB
    stable).
- **Scenario B — staggered realistic swarm** (4 agents x 3 turns x 64 tok, alternating
  generation with 1.5–4.0 s simulated CPU compile/test pauses; dynamic B=1 MTP <-> B=2..4
  batched transitions): **512 tokens exact parity**; concurrent wall **16.5 s** vs strictly
  sequential **44.1 s** = **2.68x**; scheduler observed **150 batched steps / 20 solo steps /
  max_b=4**.
- **Scenario C — fault tolerance** (kill 1 of 4 clients mid-stream after 3 tokens): remaining
  3 streams exact parity (64 tokens each), `/health` recovered to `active_slots=0/free_slots=4`,
  no leaked slot/process, follow-up request healthy.
- **v2 smoke (`BQ350002`, 5.62 GB)**: `/health model_format=BQ350002`, 4 concurrent prefix
  forks exact parity with `X-Prefix-Reused: 1`, 4 concurrent distinct prompts exact parity vs
  sequential B=1.

### B=1 (MTP) vs B=2/3/4 (batched) decode benchmark

Method: Track-2 in-process `stepbench` (repeated decode steps, `reps=4`, GPU decode tok/s;
B=1 base = same per-token rate as a sequential 4-client B=1 queue; B=1 Adaptive MTP = CLI
`--mtp --draft-k 0` reference) for all positions, plus a live server SSE measurement at
pos~512 (B=1 MTP solo stream vs B=4 concurrent forked streams) for fork TTFT and server RSS.

| pos | B=1 MTP tok/s | B=1 base/seq4 tok/s | B=2 agg (per-slot) | B=3 agg (per-slot) | B=4 agg (per-slot) |
|---:|---:|---:|---:|---:|---:|
| 512  | 50.50 | 34.02 | 59.38 (29.69) | 70.51 (23.50) | 71.08 (17.77) |
| 2048 | 46.30 | 32.66 | 57.22 (28.61) | 71.30 (23.77) | 69.56 (17.39) |
| 4096 | 54.90 | 32.97 | 57.31 (28.65) | 68.80 (22.93) | 67.55 (16.89) |
| 8192 | 52.20 | 31.92 | 53.87 (26.94) | 63.85 (21.28) | 62.98 (15.75) |

- Aggregate batched decode is **1.68–2.09x** vs the B=1 base/sequential-client rate across
  512–8192 (best at B=3/B=4; per-slot throughput drops as B grows because one weight-read
  pass is shared by B rows). Adaptive MTP remains the fastest single-stream mode (50.5–54.9
  tok/s), which is why B=1 keeps the solo MTP path.
- Live server SSE at pos~512: B=1 MTP solo **41.9 tok/s**; 4 concurrent forked streams
  **57.5 tok/s aggregate / 14.4 tok/s per-slot**, fork TTFT **117–549 ms**; `--slots 4`
  server max RSS **8.38 GiB** (`/usr/bin/time -l`, `--max-seq 2048` bench server).
- Note: MTP speculation applies only to a solo decoding stream. When 2..4 slots decode
  together the target runs one batched M=B base step per token; a stream that leaves the
  batch and continues alone runs the exact base M=1 path for the remainder of that request
  (exact greedy tokens preserved).

### Verification matrix (all passed)

- `scripts/test_swarm_e2e.py all` (Scenarios A/B/C + v2 smoke + OpenCode-shaped tool request).
- `scripts/test_serve_multislot.sh` (v1+v2 concurrent SSE parity, prefix pool fork / LRU,
  MTP/tokenizer, 16K max RSS 9.42 GiB), `test_serve_tools.sh` (v1 MTP, v1 base, v2 MTP),
  `test_serve_mtp.sh`, `test_serve_tokenizer.sh`, `test_serve_hardening.sh`,
  `test_sse_server.sh`, `test_sse_overlap.sh`, `test_agentic_sse_stage10.sh`.
- `scripts/test_batched_decode.py parity --model both --validate` (v1+v2 bit-parity cases
  A–F, `MTL_SHADER_VALIDATION=1` rc 0), `niah --model both` (4/4 distinct needles, no bleed),
  `v2parity --model v1|v2` (12/12 suites both formats), `stepbench`.
- `unit_gates`: 279 PASS (265 verify + 14 block).
