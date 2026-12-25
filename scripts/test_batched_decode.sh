#!/usr/bin/env bash
# W6-T2 hybrid batched decode verification wrapper.
# Submits every check through the single-GPU bench daemon probe FIFO (never runs the
# GPU binary directly). Usage: bash scripts/test_batched_decode.sh [parity|niah|v2parity|stepbench|bench|all]
# Env overrides: AGENT, V2_MODEL, BONSAI_V2_MODEL, PROBE_TIMEOUT, BENCH_POSITIONS.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
AGENT="${AGENT:-w6_batched_decode}"
TMO="${PROBE_TIMEOUT:-1800}"
POS="${BENCH_POSITIONS:-512,2048,4096,8192}"

probe() { # note, then py args
  local note="$1"; shift
  local args=()
  for a in "$@"; do
    if [[ "$a" == -* ]]; then args+=("--probe-argv=$a"); else args+=("--probe-argv" "$a"); fi
  done
  python3 scripts/bench_submit.py --suite probe --worktree "$ROOT" --agent "$AGENT" \
    --note "$note" --probe-timeout "$TMO" --probe-argv python3 --probe-argv scripts/test_batched_decode.py "${args[@]}"
}

rc=0
mode="${1:-all}"
case "$mode" in
  parity)
    probe "W6-T2 parity v1+v2 (batched B=2/3/4, join/leave, chunk512, hybrid+solo MTP, validation)" \
      parity --model both --validate || rc=1
    ;;
  niah)
    probe "W6-T2 NIAH isolation B=4 P=4096 v1+v2" niah --model both --niah-pos 4096 --max-new 16 || rc=1
    ;;
  v2parity)
    probe "W6-T2 12-suite parity v1" v2parity --model v1 || rc=1
    probe "W6-T2 12-suite parity v2 vs cached v1 tokens" v2parity --model v2 || rc=1
    ;;
  stepbench)
    probe "W6-T2 stepbench v1+v2 (in-process repeated decode steps B=1..4 + B=1 base/MTP refs)" \
      stepbench --model both --positions "$POS" --reps "${REPS:-8}" || rc=1
    ;;
  bench)
    probe "W6-T2 bench v1 (B=1 base/MTP, seq4, batched B=2/3/4, incl. prefill TTFT)" bench --model v1 --positions "$POS" || rc=1
    probe "W6-T2 bench v2 (B=1 base/MTP, seq4, batched B=2/3/4, incl. prefill TTFT)" bench --model v2 --positions "$POS" || rc=1
    ;;
  all)
    "$0" parity || rc=1
    "$0" niah || rc=1
    "$0" v2parity || rc=1
    "$0" stepbench || rc=1
    ;;
  *)
    echo "usage: $0 [parity|niah|v2parity|stepbench|bench|all]" >&2; exit 2 ;;
esac
exit "$rc"
