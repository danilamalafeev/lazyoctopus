#!/usr/bin/env bash
# T23 Stage 10 live verification: 8K long-context stability, peak RSS and
# chunked-prefill exact parity (`bonsai2_llm`).
#
# Runs (single GPU, ~2-3 min, daemon must be idle):
#   A) pp8192:  P=8192 prompt, --max-new 8 --max-seq 12288
#        default (T19 auto chunk C=512) vs --prefill-chunk 0
#        -> token CSV identical (exact greedy parity), TTFT/tok/s, peak RSS, speedup
#   B) pos8192 Adaptive MTP: --mtp ... --draft-k 0, P=8192, --max-new 32 --max-seq 12288
#        default chunking vs --prefill-chunk 0
#        -> token CSV identical, TTFT, GPU/Wall decode tok/s, accept stats, peak RSS
#   C) pos8192 Base decode: P=8192, --max-new 32 --max-seq 12288 (default chunking)
#        -> report TTFT, GPU/Wall decode tok/s, peak RSS (LONGCTX_BASE_UNCHUNKED=1 adds
#           the unchunked parity run too)
#
# Peak RSS comes from `/usr/bin/time -l` ("maximum resident set size", bytes).
# Prompt CSV is the deterministic daemon LCG prompt in [100, 50100) (EOS 248044).
#
# Exit 0 = PASS, non-zero = FAIL. Requires bash, python3 (stdlib only).
# Run ONLY when the single-GPU bench daemon is idle (starts model processes).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
MTP="${MTP:-$ROOT/models/bonsai-2.5-27b-mtp.bm2}"
BASE_UNCHUNKED="${LONGCTX_BASE_UNCHUNKED:-0}"

[ -x "$BIN" ] || { echo "FAIL: missing binary $BIN (run ./scripts/quiet_build.sh)"; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: missing model $MODEL"; exit 1; }

echo "[T23] worktree: $ROOT"
echo "[T23] model: $MODEL"
if [ -f "$MTP" ]; then
  echo "[T23] mtp:   $MTP"
else
  echo "[T23] mtp:   (missing $MTP; MTP part will FAIL)"
fi

python3 - "$ROOT" "$BIN" "$MODEL" "$MTP" "$BASE_UNCHUNKED" <<'PY'
import os, re, subprocess, sys, time

root, binp, model, mtp, base_unchunked = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "1"

TIMING_RE = re.compile(
    r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms \| Decode \((\d+) tok\): "
    r"([0-9.]+) ms/tok GPU \(([0-9.]+) tok/s\) \| ([0-9.]+) ms/tok wall \(([0-9.]+) tok/s\)")
TOKENS_RE = re.compile(r"^\s*(\d+(?:,\d+)*)\s*$", re.M)
RSS_RE = re.compile(r"(\d+)\s+maximum resident set size")
# T20/T23 Adaptive MTP stderr stats line (extra diagnostic, not part of TIMING_RE)
MTP_RE = re.compile(
    r"MTP \(adaptive 1\.\.2, thr=([0-9.]+)\): rounds=(\d+) \(k1=(\d+), k2=(\d+)\) \| "
    r"accept=(\d+)/(\d+) \(([0-9.]+)%\) \| ([0-9.]+) tok/round")
ERR_RE = re.compile(r"\b(error|exception|failed|abort|nan|inf)\b", re.I)

fails = []
def check(cond, msg):
    if cond:
        print(f"PASS: {msg}", flush=True)
    else:
        print(f"FAIL: {msg}", flush=True)
        fails.append(msg)
    return cond

def lcg_csv(n):
    return ",".join(str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(n))

PROMPT_8192 = lcg_csv(8192)

def run(label, extra_args, expect_prompt=8192):
    args = ["/usr/bin/time", "-l", binp, "--model", model] + extra_args
    t0 = time.time()
    print(f"[T23] run {label}: {' '.join(['bonsai2_llm'] + extra_args[:2])} ...", flush=True)
    p = subprocess.run(args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, timeout=600)
    dt = time.time() - t0
    out, err = p.stdout or "", p.stderr or ""
    tm = TIMING_RE.findall(err)
    rss = RSS_RE.findall(err)
    toks = TOKENS_RE.findall(out)
    res = {
        "label": label, "rc": p.returncode, "elapsed_s": dt,
        "ttft_ms": None, "prompt_tok": None, "prefill_tok_s": None,
        "gpu_tok_s": None, "wall_tok_s": None, "decode_tok": None,
        "rss_mb": None, "tokens": None, "mtp": None,
        "stderr_tail": err[-600:],
    }
    ok = (p.returncode == 0)
    if tm:
        pt, tt, dtok, gms, gts, wms, wts = tm[-1]
        res.update(prompt_tok=int(pt), ttft_ms=float(tt), decode_tok=int(dtok),
                   gpu_tok_s=float(gts), wall_tok_s=float(wts),
                   prefill_tok_s=float(pt) * 1000.0 / float(tt) if float(tt) > 0 else 0.0)
    if rss:
        res["rss_mb"] = int(rss[-1]) / (1024.0 * 1024.0)
    if toks:
        try:
            res["tokens"] = [int(x) for x in toks[-1].split(",")]
        except ValueError:
            res["tokens"] = None
    mm = MTP_RE.findall(err)
    if mm:
        thr, rounds, k1, k2, acc, drafted, pct, tpr = mm[-1]
        res["mtp"] = {"rounds": int(rounds), "k1": int(k1), "k2": int(k2),
                      "accepted": int(acc), "drafted": int(drafted),
                      "accept_pct": float(pct), "tok_per_round": float(tpr), "thr": float(thr)}
    check(ok, f"{label}: exited rc={res['rc']} ({dt:.1f}s)")
    if not ok:
        print(err[-1200:], flush=True)
    check(res["ttft_ms"] is not None, f"{label}: TIMING line parsed (TTFT {res['ttft_ms']} ms, prompt {res['prompt_tok']})")
    if res["prompt_tok"] is not None:
        check(res["prompt_tok"] == expect_prompt, f"{label}: prompt tok {res['prompt_tok']} == {expect_prompt}")
    check(res["tokens"] is not None and len(res["tokens"]) >= 1,
          f"{label}: token CSV parsed ({len(res['tokens']) if res['tokens'] else 0} tokens)")
    check(res["rss_mb"] is not None, f"{label}: peak RSS parsed ({res['rss_mb'] and round(res['rss_mb'], 0)} MB)")
    if res["rss_mb"] is not None:
        check(res["rss_mb"] < 40960.0, f"{label}: peak RSS {res['rss_mb']:.0f} MB < 40 GB cap")
    return res

t_start = time.time()

# ---------------- A) pp8192 chunked (default) vs unchunked -----------------------
pp_args = ["--prompt-ids", PROMPT_8192, "--max-new", "8", "--max-seq", "12288"]
pp_chunk = run("pp8192 default chunk(C=512)", pp_args)
pp_full = run("pp8192 --prefill-chunk 0", pp_args + ["--prefill-chunk", "0"])
if pp_chunk["tokens"] is not None and pp_full["tokens"] is not None:
    check(pp_chunk["tokens"] == pp_full["tokens"],
          f"pp8192 chunked vs unchunked exact greedy token parity ({len(pp_chunk['tokens'])} tokens: {pp_chunk['tokens']})")
    exp_len = 8
    if len(pp_chunk["tokens"]) < exp_len:
        print(f"[T23] note: pp8192 generated {len(pp_chunk['tokens'])} < {exp_len} tokens (EOS before max-new)")
if pp_chunk["ttft_ms"] and pp_full["ttft_ms"]:
    sp_ttft = pp_full["ttft_ms"] / pp_chunk["ttft_ms"]
    print(f"[T23] pp8192 TTFT: chunked={pp_chunk['ttft_ms']:.0f} ms ({pp_chunk['prefill_tok_s']:.1f} tok/s) | "
          f"unchunked={pp_full['ttft_ms']:.0f} ms ({pp_full['prefill_tok_s']:.1f} tok/s) | chunk speedup={sp_ttft:.2f}x", flush=True)
    print(f"[T23] pp8192 peak RSS: chunked={pp_chunk['rss_mb']:.0f} MB | unchunked={pp_full['rss_mb']:.0f} MB", flush=True)
    check(sp_ttft > 1.0, f"pp8192 chunked prefill faster than unchunked ({sp_ttft:.2f}x > 1.0x)")

# ---------------- B) pos8192 Adaptive MTP: default vs unchunked ------------------
mtp_args = ["--mtp", mtp, "--draft-k", "0", "--prompt-ids", PROMPT_8192,
            "--max-new", "32", "--max-seq", "12288"]
mt_chunk = run("pos8192 MTP adaptive default chunk", mtp_args)
mt_full = run("pos8192 MTP adaptive --prefill-chunk 0", mtp_args + ["--prefill-chunk", "0"])
if mt_chunk["tokens"] is not None and mt_full["tokens"] is not None:
    check(mt_chunk["tokens"] == mt_full["tokens"],
          f"pos8192 MTP chunked vs unchunked exact greedy token parity ({len(mt_chunk['tokens'])} tokens: {mt_chunk['tokens']})")
    if len(mt_chunk["tokens"]) < 32:
        print(f"[T23] note: pos8192 MTP generated {len(mt_chunk['tokens'])} < 32 tokens (EOS before max-new)")
for tag, r in (("chunked", mt_chunk), ("unchunked", mt_full)):
    m = r["mtp"]
    check(m is not None, f"pos8192 MTP {tag}: adaptive accept stats line parsed")
    if m:
        print(f"[T23] pos8192 MTP {tag}: TTFT={r['ttft_ms']:.0f} ms | GPU={r['gpu_tok_s']:.1f} tok/s "
              f"Wall={r['wall_tok_s']:.1f} tok/s | accept={m['accepted']}/{m['drafted']} ({m['accept_pct']:.1f}%) "
              f"rounds={m['rounds']} (k1={m['k1']}, k2={m['k2']}) {m['tok_per_round']:.2f} tok/round | "
              f"RSS={r['rss_mb']:.0f} MB", flush=True)
if mt_chunk["ttft_ms"] and mt_full["ttft_ms"]:
    sp_m = mt_full["ttft_ms"] / mt_chunk["ttft_ms"]
    print(f"[T23] pos8192 MTP chunked prefill speedup={sp_m:.2f}x (TTFT {mt_full['ttft_ms']:.0f} -> {mt_chunk['ttft_ms']:.0f} ms)", flush=True)

# ---------------- C) pos8192 Base decode: default (and optional unchunked) --------
base_args = ["--prompt-ids", PROMPT_8192, "--max-new", "32", "--max-seq", "12288"]
bs_chunk = run("pos8192 base default chunk", base_args)
print(f"[T23] pos8192 Base: TTFT={bs_chunk['ttft_ms']:.0f} ms | GPU={bs_chunk['gpu_tok_s']:.1f} tok/s "
      f"Wall={bs_chunk['wall_tok_s']:.1f} tok/s | RSS={bs_chunk['rss_mb']:.0f} MB | tokens={bs_chunk['tokens']}", flush=True)
if base_unchunked:
    bs_full = run("pos8192 base --prefill-chunk 0", base_args + ["--prefill-chunk", "0"])
    if bs_chunk["tokens"] is not None and bs_full["tokens"] is not None:
        check(bs_chunk["tokens"] == bs_full["tokens"],
              f"pos8192 Base chunked vs unchunked exact greedy token parity ({len(bs_chunk['tokens'])} tokens)")

print(f"[T23] total wall: {time.time() - t_start:.1f}s", flush=True)

if fails:
    print(f"\n[T23] LONGCTX FAILED ({len(fails)} checks):", flush=True)
    for f in fails:
        print("  -", f, flush=True)
else:
    print("\n[T23] ALL LONGCTX 8K TESTS PASSED", flush=True)
sys.exit(0 if not fails else 1)
PY
