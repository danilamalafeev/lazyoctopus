#!/usr/bin/env bash
# T04_prefix_cache_27b functional test — prefix-state snapshot/restore parity + TTFT reuse speedup.
#
#   (a) baseline: full prompt P+S, greedy, --max-new 8 --max-seq 4096  -> token csv + TTFT
#   (b) save:     --save-prefix for prefix P                           -> binary snapshot
#   (c) load:     full prompt P+S with --load-prefix                   -> token csv + TTFT
#   (d) assert token csv identical, print reused TTFT vs full TTFT speedup
#
# Worktree-safe: resolves repo root from this script's location and cds there
# (bonsai2_llm loads shaders/qwen35_ops.metal and models/ relative to cwd).
# Exits 0 on PASS, 1 on FAIL. Run when the single-GPU bench daemon is idle.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT" || exit 1

BIN="$ROOT/build/bonsai2_llm"
if [ ! -x "$BIN" ]; then
  echo "[T04] building bonsai2_llm with ./scripts/quiet_build.sh ..."
  ./scripts/quiet_build.sh || { echo "[T04] FAIL: build failed"; exit 1; }
fi
if [ ! -x "$BIN" ]; then
  echo "[T04] FAIL: missing $BIN"
  exit 1
fi

MODEL="${T04_MODEL:-models/bonsai-2.5-27b.bq35}"
P="${T04_PREFIX_LEN:-512}"
S="${T04_SUFFIX_LEN:-512}"
MAX_NEW="${T04_MAX_NEW:-8}"
MAX_SEQ="${T04_MAX_SEQ:-4096}"
TOTAL=$((P + S))

if [ ! -f "$MODEL" ]; then
  echo "[T04] FAIL: model file not found: $MODEL (cwd=$ROOT)"
  exit 1
fi

# Deterministic prompt ids in [100, 50100), same LCG as scripts/bench_daemon.py prompt_csv().
PROMPT_CSV="$(python3 - "$TOTAL" <<'PY'
import sys
n = int(sys.argv[1])
print(",".join(str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(n)))
PY
)"
PREFIX_CSV="$(python3 - "$P" <<'PY'
import sys
n = int(sys.argv[1])
print(",".join(str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(n)))
PY
)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/t04_prefix_cache.XXXXXX")" || exit 1
trap 'rm -rf "$TMP"' EXIT

PFX="$TMP/prefix.bin"
BASE_OUT="$TMP/base.out";  BASE_ERR="$TMP/base.err"
SAVE_OUT="$TMP/save.out";  SAVE_ERR="$TMP/save.err"
LOAD_OUT="$TMP/load.out";  LOAD_ERR="$TMP/load.err"

echo "[T04] worktree: $ROOT"
echo "[T04] model: $MODEL | prefix=$P suffix=$S total=$TOTAL max_new=$MAX_NEW max_seq=$MAX_SEQ"

echo "[T04] (a) baseline full prompt P+S ..."
"$BIN" --model "$MODEL" --prompt-ids "$PROMPT_CSV" --max-new "$MAX_NEW" --max-seq "$MAX_SEQ" \
  >"$BASE_OUT" 2>"$BASE_ERR"
RC_A=$?

echo "[T04] (b) save prefix state for P=$P ..."
"$BIN" --model "$MODEL" --prompt-ids "$PREFIX_CSV" --max-new 1 --max-seq "$MAX_SEQ" \
  --save-prefix "$PFX" >"$SAVE_OUT" 2>"$SAVE_ERR"
RC_B=$?

echo "[T04] (c) load prefix state and continue with full prompt P+S ..."
"$BIN" --model "$MODEL" --prompt-ids "$PROMPT_CSV" --max-new "$MAX_NEW" --max-seq "$MAX_SEQ" \
  --load-prefix "$PFX" >"$LOAD_OUT" 2>"$LOAD_ERR"
RC_C=$?

echo "[T04] run exit codes: baseline=$RC_A save=$RC_B load=$RC_C"

python3 - "$RC_A" "$RC_B" "$RC_C" "$BASE_OUT" "$LOAD_OUT" "$BASE_ERR" "$SAVE_ERR" "$LOAD_ERR" "$PFX" "$P" "$S" <<'PY'
import os, re, sys

rc_a, rc_b, rc_c = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
base_out_p, load_out_p = sys.argv[4], sys.argv[5]
base_err_p, save_err_p, load_err_p = sys.argv[6], sys.argv[7], sys.argv[8]
pfx_path, P, S = sys.argv[9], int(sys.argv[10]), int(sys.argv[11])
TOTAL = P + S

def read(p):
    try:
        return open(p, "r", errors="replace").read()
    except OSError:
        return ""

base_err, save_err, load_err = read(base_err_p), read(save_err_p), read(load_err_p)
base_tok_s, load_tok_s = read(base_out_p).strip(), read(load_out_p).strip()

def toks(s):
    return [int(x) for x in s.replace("\n", "").split(",") if x.strip() != ""]

def ttft_line(err):
    ms = re.findall(r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms", err)
    if not ms:
        return None, None
    return int(ms[-1][0]), float(ms[-1][1])

def tail(s, n=800):
    return s[-n:] if len(s) > n else s

reasons = []
if rc_a != 0:
    reasons.append(f"baseline exited rc={rc_a}")
if rc_b != 0:
    reasons.append(f"save-prefix exited rc={rc_b}")
if rc_c != 0:
    reasons.append(f"load-prefix exited rc={rc_c}")

if not os.path.exists(pfx_path):
    reasons.append("snapshot file was not created")
    pfx_mb = 0.0
else:
    pfx_mb = os.path.getsize(pfx_path) / 1e6
    if os.path.getsize(pfx_path) < 1_000_000:
        reasons.append(f"snapshot file suspiciously small ({pfx_mb:.3f} MB)")
print(f"[T04] snapshot file size: {pfx_mb:.1f} MB")

m_save = re.search(r"PREFIX saved pos=(\d+) -> .*? \(([0-9.]+) MB\) \| prefill ([0-9.]+) ms", save_err)
if not m_save:
    reasons.append("missing 'PREFIX saved' line in save stderr")
elif int(m_save.group(1)) != P:
    reasons.append(f"PREFIX saved pos={m_save.group(1)} != prefix_len {P}")

m_load = re.search(
    r"PREFIX restored pos=(\d+) from .*? \(([0-9.]+) MB\) in ([0-9.]+) ms \| suffix (\d+) tok prefill ([0-9.]+) ms \| total TTFT ([0-9.]+) ms",
    load_err)
restore_ms = None
suffix_prefill_ms = None
if not m_load:
    reasons.append("missing 'PREFIX restored' line in load stderr")
else:
    r_pos, r_suffix = int(m_load.group(1)), int(m_load.group(4))
    restore_ms = float(m_load.group(3))
    suffix_prefill_ms = float(m_load.group(5))
    if r_pos != P:
        reasons.append(f"restored pos={r_pos} != prefix_len {P}")
    if r_suffix != S:
        reasons.append(f"suffix token count={r_suffix} != S={S}")

base_toks, load_toks = toks(base_tok_s), toks(load_tok_s)
if not base_toks:
    reasons.append("baseline produced no tokens")
if not load_toks:
    reasons.append("load-prefix produced no tokens")
if base_toks != load_toks:
    diff = next((i for i, (a, b) in enumerate(zip(base_toks, load_toks)) if a != b),
                min(len(base_toks), len(load_toks)))
    reasons.append(f"token csv mismatch at idx {diff}: base_len={len(base_toks)} load_len={len(load_toks)}")

b_n, b_ttft = ttft_line(base_err)
l_n, l_ttft = ttft_line(load_err)
if b_ttft is None:
    reasons.append("baseline TTFT line missing")
if l_ttft is None:
    reasons.append("load TTFT line missing")
if b_n is not None and b_n != TOTAL:
    reasons.append(f"baseline TTFT prompt tok={b_n} != {TOTAL}")
if l_n is not None and l_n != TOTAL:
    reasons.append(f"load TTFT prompt tok={l_n} != {TOTAL}")

speedup = (b_ttft / l_ttft) if (b_ttft and l_ttft and l_ttft > 0) else None

print(f"[T04] baseline tokens ({len(base_toks)}): {base_toks}")
print(f"[T04] loaded   tokens ({len(load_toks)}): {load_toks}")
print(f"[T04] baseline TTFT: {b_ttft:.2f} ms (prompt {b_n} tok)")
if restore_ms is not None:
    print(f"[T04] loaded  TTFT: {l_ttft:.2f} ms total = {restore_ms:.2f} ms restore + {suffix_prefill_ms:.2f} ms suffix prefill (prompt {l_n} tok)")
else:
    print(f"[T04] loaded  TTFT: {l_ttft if l_ttft is not None else float('nan'):.2f} ms (prompt {l_n} tok)")
if speedup is not None:
    print(f"[T04] TTFT speedup (full / reused): {speedup:.3f}x")
else:
    reasons.append("TTFT speedup could not be computed")

if reasons:
    print("[T04] FAIL reasons:")
    for r in reasons:
        print("  -", r)
    if rc_a != 0 or rc_b != 0 or rc_c != 0:
        for name, e in (("baseline", base_err), ("save", save_err), ("load", load_err)):
            if e.strip():
                print(f"--- {name} stderr tail ---")
                print(tail(e))
    sys.exit(1)

if speedup is not None and speedup < 1.05:
    print(f"[T04] FAIL: reuse speedup {speedup:.3f}x < 1.05x expected")
    sys.exit(1)

print(f"[T04] PASS: token parity exact ({len(load_toks)} tokens) | prefix restore {restore_ms:.2f} ms + suffix prefill {suffix_prefill_ms:.2f} ms vs full {b_ttft:.2f} ms = {speedup:.3f}x TTFT speedup")
sys.exit(0)
PY
