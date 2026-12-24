#!/usr/bin/env python3
"""R01 W8A8 quality audit — T21 OTF INT8 MPP prefill vs FP16 OTF MPP prefill.

Sequential, stdlib-only audit driver. Reads pre-tokenized prompt ids (JSON produced
once with the Qwen3.5 tokenizer; see .research/w8a8_audit_prompts.json), invokes
build/bonsai2_llm sequentially for each prompt in both prefill modes, and computes:

  * final-token logit NRMSE, max-abs error and cosine similarity (W8A8 vs FP16)
  * top-1 agreement and top-5 set agreement/overlap between the two logit vectors
  * 32-token greedy sequence match count and first divergence (default greedy path)
  * TTFT / prefill tok/s sanity for both modes (default W8A8 vs --prefill-fp16)

Modes:
  * W8A8  : default binary path (T21 per-row INT8 W8A8 OTF MPP prefill, M>=8)
  * FP16  : same binary with --prefill-fp16 (skips T21 branch in enc_q2; FP16 OTF MPP)

Logits capture uses --dump-logits <file> with --max-new 1 (raw native float32 [V],
V=248320). Greedy 32-token runs do NOT pass --dump-logits, so they measure the
unmodified default greedy path (ps.lm_arg + argmax_reduce). All invocations are
strictly sequential; never run concurrently with other GPU work.

Usage:
    python3 scripts/audit_w8a8_quality.py \
        --prompts .research/w8a8_audit_prompts.json \
        --out .research/w8a8_audit_results.json
"""

from __future__ import annotations

import argparse
import array
import datetime as _dt
import hashlib
import heapq
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO_ROOT / "build" / "bonsai2_llm"
DEFAULT_MODEL = REPO_ROOT / "models" / "bonsai-2.5-27b.bq35"
DEFAULT_PROMPTS = REPO_ROOT / ".research" / "w8a8_audit_prompts.json"
DEFAULT_OUT = REPO_ROOT / ".research" / "w8a8_audit_results.json"
DEFAULT_MAX_SEQ = 6144
DEFAULT_VOCAB = 248320

TTFT_RE = re.compile(
    r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms \| Decode \((\d+) tok\): "
    r"([0-9.]+) ms/tok GPU \(([0-9.]+) tok/s\) \| ([0-9.]+) ms/tok wall \(([0-9.]+) tok/s\)"
)
LOGITS_RE = re.compile(
    r"LOGITS dumped V=(\d+) float32 \([^)]*\) -> (\S+) \| greedy_argmax=(\d+) \(([-0-9.eE+]+)\)"
)
TOKEN_LINE_RE = re.compile(r"^\s*(\d+(?:,\d+)*)\s*$")


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def parse_token_line(stdout: str) -> list[int]:
    # The binary prints generated token ids as a single CSV line on stdout.
    for line in reversed(stdout.splitlines()):
        m = TOKEN_LINE_RE.match(line)
        if m:
            return [int(x) for x in m.group(1).split(",")]
    raise RuntimeError(f"No token id CSV line found in stdout: {stdout!r}")


def parse_stderr_metrics(stderr: str) -> dict:
    out: dict = {}
    m = TTFT_RE.search(stderr)
    if m:
        prompt_tok = int(m.group(1))
        ttft_ms = float(m.group(2))
        dec_tok = int(m.group(3))
        out["ttft_ms"] = ttft_ms
        out["prefill_tok_s"] = (1000.0 * prompt_tok / ttft_ms) if ttft_ms > 0 else None
        out["decode_tokens"] = dec_tok
        out["decode_ms_per_tok_gpu"] = float(m.group(4))
        out["decode_tok_s_gpu"] = float(m.group(5))
        out["decode_ms_per_tok_wall"] = float(m.group(6))
        out["decode_tok_s_wall"] = float(m.group(7))
    lm = LOGITS_RE.search(stderr)
    if lm:
        out["logits_vocab"] = int(lm.group(1))
        out["logits_greedy_argmax"] = int(lm.group(3))
        out["logits_greedy_argmax_value"] = float(lm.group(4))
    return out


def run_engine(binary: pathlib.Path, model: pathlib.Path, ids: list[int], max_new: int,
               max_seq: int, prefill_fp16: bool, dump_logits: pathlib.Path | None,
               timeout_s: float) -> dict:
    cmd = [
        str(binary), "--model", str(model),
        "--prompt-ids", ",".join(str(t) for t in ids),
        "--max-new", str(max_new),
        "--max-seq", str(max_seq),
        "--temp", "0",
    ]
    if prefill_fp16:
        cmd.append("--prefill-fp16")
    if dump_logits is not None:
        cmd += ["--dump-logits", str(dump_logits)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                          timeout=timeout_s)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"bonsai2_llm failed rc={proc.returncode} cmd={' '.join(cmd[:7])} ...\n"
            f"stderr:\n{proc.stderr[-4000:]}"
        )
    tokens = parse_token_line(proc.stdout)
    metrics = parse_stderr_metrics(proc.stderr)
    metrics["wall_s"] = wall_s
    metrics["tokens"] = tokens
    return metrics


def load_logits(path: pathlib.Path, vocab: int) -> array.array:
    data = path.read_bytes()
    expected = vocab * 4
    if len(data) != expected:
        raise RuntimeError(f"{path}: logits size {len(data)} != {expected} (V={vocab} float32)")
    arr = array.array("f")
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
    if not all(math.isfinite(x) for x in arr):
        raise RuntimeError(f"{path}: non-finite logits")
    return arr


def top_k_ids(vals: array.array, k: int) -> list[int]:
    # Deterministic tie-break: larger value, then lower token id.
    return heapq.nlargest(k, range(len(vals)), key=lambda i: (vals[i], -i))


def logits_metrics(w8: array.array, fp: array.array, vocab: int) -> dict:
    if len(w8) != vocab or len(fp) != vocab:
        raise RuntimeError("logits length mismatch")
    n = vocab
    diff_sq = 0.0
    ref_sq = 0.0
    w_sq = 0.0
    dot = 0.0
    max_abs = 0.0
    max_abs_w = 0.0
    max_abs_f = 0.0
    argmax_w = 0
    argmax_f = 0
    best_w = w8[0]
    best_f = fp[0]
    for i in range(n):
        a = w8[i]
        b = fp[i]
        d = a - b
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad
        aa = abs(a)
        ab = abs(b)
        if aa > max_abs_w:
            max_abs_w = aa
        if ab > max_abs_f:
            max_abs_f = ab
        diff_sq += d * d
        ref_sq += b * b
        w_sq += a * a
        dot += a * b
        if a > best_w:
            best_w = a
            argmax_w = i
        if b > best_f:
            best_f = b
            argmax_f = i
    nrmse = math.sqrt(diff_sq / ref_sq) if ref_sq > 0.0 else float("nan")
    cos = dot / math.sqrt(w_sq * ref_sq) if (w_sq > 0.0 and ref_sq > 0.0) else float("nan")
    top5_w = top_k_ids(w8, 5)
    top5_f = top_k_ids(fp, 5)
    return {
        "vocab": vocab,
        "nrmse": nrmse,
        "rmse": math.sqrt(diff_sq / n),
        "l2_err": math.sqrt(diff_sq),
        "l2_ref": math.sqrt(ref_sq),
        "max_abs_err": max_abs,
        "max_abs_logit_w8a8": max_abs_w,
        "max_abs_logit_fp16": max_abs_f,
        "cosine": cos,
        "top1_w8a8": argmax_w,
        "top1_fp16": argmax_f,
        "top1_agree": argmax_w == argmax_f,
        "top5_w8a8": top5_w,
        "top5_fp16": top5_f,
        "top5_set_equal": set(top5_w) == set(top5_f),
        "top5_overlap": len(set(top5_w) & set(top5_f)),
        "top5_same_order": top5_w == top5_f,
    }


def greedy_compare(seq_w: list[int], seq_f: list[int], max_new: int) -> dict:
    matching = 0
    common_prefix = 0
    first_div = None
    prefix_open = True
    for i in range(max_new):
        a = seq_w[i] if i < len(seq_w) else None
        b = seq_f[i] if i < len(seq_f) else None
        if a is not None and b is not None and a == b:
            matching += 1
            if prefix_open:
                common_prefix += 1
        else:
            prefix_open = False
            if first_div is None:
                first_div = {"index": i, "w8a8": a, "fp16": b}
    return {
        "max_new": max_new,
        "w8a8_len": len(seq_w),
        "fp16_len": len(seq_f),
        "matching_count": matching,
        "match_rate": matching / max_new if max_new > 0 else 0.0,
        "common_prefix_len": common_prefix,
        "first_divergence": first_div,
        "identical": matching == max_new and len(seq_w) == len(seq_f) == max_new,
    }


def summarize(results: dict, args: argparse.Namespace) -> None:
    rows = results["prompts"]
    print("\n=== W8A8 vs FP16 prefill quality audit ===")
    print(f"{'prompt':24s} {'P':>5s} {'NRMSE':>8s} {'maxAbs':>9s} {'cos':>10s} "
          f"{'top1':>4s} {'top5':>5s} {'greedy':>7s} {'W8A8 tok/s':>10s} {'FP16 tok/s':>10s}")
    for r in rows:
        lm = r["logits"]
        gr = r["greedy32"]
        tw = r["timing"]["w8a8_greedy32"]["prefill_tok_s"]
        tf = r["timing"]["fp16_greedy32"]["prefill_tok_s"]
        print(f"{r['id']:24s} {r['num_tokens']:5d} {lm['nrmse']:8.5f} {lm['max_abs_err']:9.4f} "
              f"{lm['cosine']:10.7f} {'OK' if lm['top1_agree'] else 'NO':>4s} "
              f"{lm['top5_overlap']}/5 {'':>1s} {gr['matching_count']:2d}/{gr['max_new']:2d} "
              f"{tw:10.1f} {tf:10.1f}")
    nrmse = [r["logits"]["nrmse"] for r in rows]
    maxabs = [r["logits"]["max_abs_err"] for r in rows]
    cos = [r["logits"]["cosine"] for r in rows]
    top1 = sum(1 for r in rows if r["logits"]["top1_agree"])
    top5 = sum(1 for r in rows if r["logits"]["top5_set_equal"])
    top5_ov = [r["logits"]["top5_overlap"] for r in rows]
    gm = [r["greedy32"]["matching_count"] for r in rows]
    print(f"\nSummary: NRMSE {min(nrmse):.5f}..{max(nrmse):.5f} | maxAbs {min(maxabs):.4f}..{max(maxabs):.4f} | "
          f"cos {min(cos):.7f}..{max(cos):.7f}")
    print(f"Top-1 agreement {top1}/{len(rows)} | top-5 set equal {top5}/{len(rows)} "
          f"| top-5 overlap {min(top5_ov)}..{max(top5_ov)}/5 | greedy match "
          f"{min(gm)}..{max(gm)}/{args.max_new} total {sum(gm)}/{len(rows) * args.max_new}")
    print(f"Results JSON: {args.out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=pathlib.Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--binary", type=pathlib.Path, default=DEFAULT_BINARY)
    ap.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    ap.add_argument("--baseline-model", type=pathlib.Path, default=None,
                    help="optional model used for --prefill-fp16 baseline runs (default: --model); "
                         "for BQ350002 (v2) pass the equivalent BQ350001 v1 model because v2 has no FP16 prefill path")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    ap.add_argument("--only", default="", help="comma-separated prompt ids to run (default: all)")
    ap.add_argument("--timeout", type=float, default=900.0, help="per-invocation timeout seconds")
    args = ap.parse_args()

    prompts_path = args.prompts if args.prompts.is_absolute() else (REPO_ROOT / args.prompts)
    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    binary = args.binary if args.binary.is_absolute() else (REPO_ROOT / args.binary)
    model = args.model if args.model.is_absolute() else (REPO_ROOT / args.model)
    baseline_model = (args.baseline_model if args.baseline_model is not None else model)
    if not baseline_model.is_absolute():
        baseline_model = (REPO_ROOT / baseline_model)
    if not baseline_model.exists():
        raise SystemExit(f"Baseline model not found: {baseline_model}")
    if not prompts_path.exists():
        raise SystemExit(f"Prompts JSON not found: {prompts_path}")
    if not binary.exists():
        raise SystemExit(f"Engine binary not found: {binary} (run ./scripts/quiet_build.sh)")
    if not model.exists():
        raise SystemExit(f"Model not found: {model}")

    payload = json.loads(prompts_path.read_text())
    vocab = int(payload.get("model_vocab_size", DEFAULT_VOCAB))
    prompts = payload["prompts"]
    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        prompts = [p for p in prompts if p["id"] in wanted]
        if not prompts:
            raise SystemExit(f"No prompts matched --only {args.only}")

    meta = {
        "track": "R01_w8a8_quality_gate",
        "timestamp": now_iso(),
        "binary": str(binary),
        "model": str(model),
        "baseline_model": str(baseline_model),
        "baseline_model_note": ("FP16 baseline uses --baseline-model (defaults to --model); "
                                "pass the equivalent BQ350001 v1 model when auditing BQ350002 v2 "
                                "because --prefill-fp16 is unsupported for BQ350002"),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "prompts_json": str(prompts_path),
        "prompts_json_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        "tokenizer": payload.get("tokenizer"),
        "tokenizer_vocab_size": payload.get("tokenizer_vocab_size"),
        "model_vocab_size": vocab,
        "eos_token_id": payload.get("eos_token_id"),
        "max_new": args.max_new,
        "max_seq": args.max_seq,
        "prefill_chunk": 512,
        "prefill_chunk_note": "default CLI C=512 auto for M>512 and M%256==0 (T19), used for 2048/4096 prompts and any P multiple of 256",
        "command_template": [
            "build/bonsai2_llm", "--model", "models/bonsai-2.5-27b.bq35",
            "--prompt-ids", "<comma-separated ids>", "--max-new", "1|32",
            "--max-seq", str(args.max_seq), "--temp", "0",
            "[--prefill-fp16] [--dump-logits <path>]",
        ],
        "logits_format": "raw float32 little-endian, length V=248320 (no header)",
        "definitions": {
            "nrmse": "||l_w8a8 - l_fp16||_2 / ||l_fp16||_2 over all V logits",
            "max_abs_err": "max_i |l_w8a8[i] - l_fp16[i]|",
            "cosine": "dot(l_w8a8, l_fp16) / (||l_w8a8||_2 * ||l_fp16||_2)",
            "top1_agree": "argmax token id identical (ties broken by lowest id)",
            "top5_set_equal": "top-5 token id sets identical",
            "top5_overlap": "|set(top5_w8a8) intersect set(top5_fp16)| (0..5)",
            "greedy32": f"default greedy path, max-new {args.max_new}, no --dump-logits; matching_count = equal positions across the max-new window; first_divergence reports first position where ids differ or one sequence ended",
            "prefill_tok_s": "P / (TTFT_ms / 1000), TTFT as printed by binary (GPU command-buffer prefill + lm_head/argmax or full-logits write)",
        },
    }
    results = {"meta": meta, "prompts": []}
    t_all = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = REPO_ROOT / ".research"
    tmp_root.mkdir(parents=True, exist_ok=True)

    for idx, p in enumerate(prompts):
        pid = p["id"]
        ids = [int(t) for t in p["token_ids"]]
        P = len(ids)
        if any(t < 0 or t >= vocab for t in ids):
            raise RuntimeError(f"{pid}: token id out of range for vocab {vocab}")
        print(f"[{idx + 1}/{len(prompts)}] {pid} (P={P}) ...", file=sys.stderr, flush=True)

        with tempfile.TemporaryDirectory(prefix="w8a8_tmp_", dir=str(tmp_root)) as td:
            td_path = pathlib.Path(td)
            logits_w_path = td_path / "logits_w8a8.bin"
            logits_f_path = td_path / "logits_fp16.bin"

            # 1) final-token logits capture (max-new 1, full ps.lm logits + greedy argmax)
            run_w_log = run_engine(binary, model, ids, 1, args.max_seq, False, logits_w_path, args.timeout)
            lw = load_logits(logits_w_path, vocab)
            run_f_log = run_engine(binary, baseline_model, ids, 1, args.max_seq, True, logits_f_path, args.timeout)
            lf = load_logits(logits_f_path, vocab)
            lm = logits_metrics(lw, lf, vocab)

            # 2) default greedy 32-token runs (no --dump-logits -> unmodified default path)
            run_w_g = run_engine(binary, model, ids, args.max_new, args.max_seq, False, None, args.timeout)
            run_f_g = run_engine(binary, baseline_model, ids, args.max_new, args.max_seq, True, None, args.timeout)
            gr = greedy_compare(run_w_g["tokens"], run_f_g["tokens"], args.max_new)

            # Sanity: full-logits greedy argmax should match default anti-argmax first token.
            lm["logits_argmax_matches_greedy_first"] = {
                "w8a8": bool(run_w_g["tokens"] and lm["top1_w8a8"] == run_w_g["tokens"][0]),
                "fp16": bool(run_f_g["tokens"] and lm["top1_fp16"] == run_f_g["tokens"][0]),
            }

        w_g_ttft = run_w_g["ttft_ms"]
        f_g_ttft = run_f_g["ttft_ms"]
        timing = {
            "w8a8_logits_run": {k: v for k, v in run_w_log.items() if k != "tokens"} | {"token": run_w_log["tokens"][0]},
            "fp16_logits_run": {k: v for k, v in run_f_log.items() if k != "tokens"} | {"token": run_f_log["tokens"][0]},
            "w8a8_greedy32": run_w_g,
            "fp16_greedy32": run_f_g,
            "prefill_speedup_w8a8_vs_fp16": (f_g_ttft / w_g_ttft) if w_g_ttft > 0 else None,
            "prefill_tok_s_ratio_w8a8_vs_fp16": (
                run_w_g["prefill_tok_s"] / run_f_g["prefill_tok_s"]
                if run_f_g.get("prefill_tok_s") else None
            ),
        }
        row = {
            "id": pid,
            "category": p["category"],
            "description": p["description"],
            "text_sha256": p.get("text_sha256"),
            "text_chars": p.get("text_chars"),
            "num_tokens": P,
            "first_token": ids[0],
            "logits": lm,
            "greedy32": gr,
            "timing": timing,
        }
        results["prompts"].append(row)
        results["meta"]["elapsed_s"] = time.perf_counter() - t_all
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
        print(f"    NRMSE={lm['nrmse']:.5f} maxAbs={lm['max_abs_err']:.4f} cos={lm['cosine']:.7f} "
              f"top1={'OK' if lm['top1_agree'] else 'NO'} top5={lm['top5_overlap']}/5 "
              f"greedy={gr['matching_count']}/{args.max_new} "
              f"W8A8={run_w_g.get('prefill_tok_s', 0):.1f} tok/s FP16={run_f_g.get('prefill_tok_s', 0):.1f} tok/s",
              file=sys.stderr, flush=True)

    results["meta"]["elapsed_s"] = time.perf_counter() - t_all
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    summarize(results, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
