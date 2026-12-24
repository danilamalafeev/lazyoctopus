---
name: metal-opt-loop
description: Use when running a single-hypothesis kernel/engine optimization loop on the Ternary Metal Engine (quiet build -> single-GPU benchmark daemon -> verdict -> experiment card).
---

# Metal Optimization Loop (single hypothesis, evidence-driven)

Workflow for every researcher hypothesis in this repo:

1. **Read memory first**
   - `.research/DEAD_ENDS.md` (never re-test a documented dead end without a new mechanism)
   - `.research/CODE_MAP.md` (exact file / kernel / line ranges; for T01 also `.research/WIP_NOTES.md` + `.research/wip_agy_stage8.patch`)
   - `.research/BOARD.md` (claim your task id)
2. **Check the leaderboard** (`read_leaderboard` via `bench_manager` MCP, or
   `curl -s http://127.0.0.1:8765/leaderboard?n=10`).
3. **State roofline & bottleneck in one sentence** — e.g. `27B pos=1024 profile: FullAttn 8.21 ms of 33.50 ms;
   24 q-heads x 1024-token KV scan on 24 TGs; target occupancy/split-KV`. No blind edits.
4. **Make ONE focused edit.** Do not mix renames/refactors with the hypothesis. No new Layout B weights;
   keep threadgroup memory <= 32 KB. Never touch `main`.
5. **Build quietly**: `./scripts/quiet_build.sh` → must print ONLY `BUILD_OK (Xs)`. On error fix your code;
   do not dump build logs into reasoning.
6. **Benchmark via daemon only** (never invoke `build/bonsai2_llm`, `build/ternary_llm`,
   `build/ternary_bench`, `build/ternary_block_bench` directly):
   ```bash
   python3 scripts/bench_submit.py --suite <suite> --pairs 3 \
     --agent <your-name> --note "<hypothesis>" [--unit-gates] [--validate]
   ```
   The daemon runs shader validation on any `.metal` change, enforces exact parity, interleaves base/cand,
   and returns compact JSON with `verdict`, medians, speedup, `drift_pct`.
   - For feature tracks (`T04`/`T05`), use `--pairs 0` for `PASS_PARITY_ONLY` or `--pairs 1` for
     parity + non-regression, plus your own explicit functional test (prefix-cache speedup / live curl SSE).
7. **Log the experiment** (atomically writes `.research/experiments/exp_NNN_<slug>.md`; use `dead_end`/`append_lesson`
   for failed ideas to distill a lesson into `.research/DEAD_ENDS.md`):
   ```bash
   curl -s -X POST http://127.0.0.1:8765/experiment/log -H 'Content-Type: application/json' -d '{...}'
   ```
   (or `log_experiment` via `bench_manager` MCP).
8. **Act on verdict immediately**:
   - `KEEP` (or `PASS_PARITY_ONLY` for feature tasks): `git add` only your focused files,
     commit on your `exp/<name>` branch with a concise message. Report commit hash.
   - anything else (`REVERT_NO_GAIN`, `FAIL_PARITY`, `FAIL_SHADER_VAL`, ...): `git checkout -- <files>`
     (or `git reset --hard HEAD`) immediately; never leave a losing edit in the worktree.
9. **Finish the board task** (`board_finish`) with verdict/commit/metric_delta; include a `lesson` if killed.
10. **Return the concise final block**: `VERDICT`, `COMMIT`, `METRIC_DELTA`, `LESSON` (nothing else lengthy).

Max 2–3 hypothesis iterations per researcher turn. Never run GPU commands concurrently outside the daemon.
