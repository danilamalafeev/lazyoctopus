# AGENTS.md — Ternary Metal Engine Research Contract

**Context:** zero-framework C++20 + Metal 3.1 / Metal 4.1 MPP LLM inference on **Apple M5 Pro**
(20 GPU cores, 48 GB Unified Memory, measured DRAM read ceiling **289.30 GB/s**).

## Roofline / hard physical facts

- `2.5-27B` active weights + SSM state/conv traffic is ~`7.1 GB/step` → hard `~24.5 ms` single-forward floor at
  `M=1` (`289.30 GB/s`). Never chase impossible `M=1` numbers.
- `27B` header: 64 layers (48 GDN + 16 FullAttn), D=5120, Dff=17408, nh=24, nkv=4, hd=256, dk=dv=128, vocab=248320.
- Read `.research/DEAD_ENDS.md` before proposing anything. Do not re-test proven dead ends without a new mechanism.

## Mandatory workflow

- **Never run GPU binaries directly** (`build/bonsai2_llm`, `build/ternary_llm`, `build/ternary_bench`,
  `build/ternary_block_bench`). The single-GPU daemon owns the GPU:
  - MCP `bench_manager` (`python3 scripts/bench_mcp.py`) or CLI `python3 scripts/bench_submit.py`.
  - Daemon: `python3 scripts/bench_daemon.py --cooldown 3.0` on `127.0.0.1:8765`.
  - Suites: `unit_gates`, `bonsai2_short_mtp`, `bonsai2_m4_mtp`, `bonsai2_pp512`, `bonsai2_pp2048`,
    `bonsai2_long_decode`, `bonsai2_pp4096`, `bonsai2_pp300_parity`, `bonsai2_long_mtp`,
    `bonsai2_pos4096_mtp`, `bonsai2_pp8192`, `bonsai2_pos8192_base`, `bonsai2_pos8192_mtp`,
    `ternary_8b_base`, `ternary_8b_specdec_k2/k3/k4`. The daemon runs
    shader validation on `.metal` changes, exact parity gate,
    interleaved A/B medians, thermal drift, and returns `KEEP` only at speedup ≥ `1.02` with parity.
- Build only with `./scripts/quiet_build.sh` (prints `BUILD_OK (Xs)` or first error lines). Keep context clean.
- Log every hypothesis with `log_experiment` (`POST /experiment/log`) → `.research/experiments/exp_NNN_<slug>.md`.
  Distill failures into `.research/DEAD_ENDS.md` (`dead_end: true`, `lesson`).
- Update board via `POST /board/claim`, `POST /board/finish`.

## Repo / git safety

- **NEVER modify `main`, NEVER commit to `main`, NEVER `git push` (or force push).**
- Orchestrator integrates only on `research/integration`; researchers work on isolated worktrees/branches
  `exp/<name>` created by `./scripts/swarm_worktrees.sh create --base research/integration <names...>`.
- Commit only verified winners (`KEEP`; `PASS_PARITY_ONLY` for feature tracks T04/T05). Revert losers immediately.
- Shared Obsidian vault: `.research/` (gitignored, symlinked into every worktree). Files: `BOARD.md`,
  `DEAD_ENDS.md`, `CODE_MAP.md`, `WIP_NOTES.md`, `experiments/`, `bench_leaderboard.jsonl`.
- Model files live in `models/` (symlinked into worktrees); never modify/delete them.

## Hard invariants

- Never duplicate `Layout B` weights in `bonsai2_llm` or LOCT v2; single-layout `2bit_g128` + OTF unpack into
  threadgroup memory (`<= 32 KB`).
- Never break `BitNet-2B-4T` `0.125x` (`2^-3`) residual scaling (`eps' = eps/64`) or FP32 max-abs scaling in
  `ffn_act_subnorm_f16`.
- Never break `O(1)` zero-copy slot-indexed GDN rollback (151 MB SSM state pool).
- Exact greedy token parity across suites is mandatory; no feature or speedup may alter outputs.
- Python stdlib only; zero pip installs.

## Local toolchain notes

- Offline `metal` compiler toolchain is missing on this Mac → CMake falls back to runtime `MTLDevice`
  `newLibraryWithSource:`. `qwen35_ops.metal` compiles as Metal 3.1; `qwen35_mpp.metal` as Metal 4.0.
- Local MPP headers:
  `$(xcrun --show-sdk-path)/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers/`
  (see `.opencode/skills/metal4-mpp/SKILL.md`).
