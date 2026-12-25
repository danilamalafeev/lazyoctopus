#!/usr/bin/env python3
"""Wave-8 numerical quality audit helper (stdlib only).

Two reusable modes for auditing a candidate numerics path (e.g. the Track-2 narrow
MPP M=8 backbone or an MMA lm_head) against an FP16 / exact-scalar reference:

  logits  Single-stream quality vs reference flags/model:
            * final-token logit NRMSE, max-abs error, cosine similarity
            * top-1 / top-5 agreement (deterministic low-id tie-break)
            * greedy max_new-token agreement / common prefix length
          Uses `--dump-logits <file> --max-new 1` for logits and a normal greedy run
          for the token sequences. Any two flag sets / models can be compared.

  batch   Batched-decode token-for-token quality / self-consistency:
            * runs `--batch-spec` with reference vs candidate flags/env (same binary),
              for B=2..8, reports per-slot greedy agreement %, exact count, first diff
              and decode tok/s delta.
            * if the binary supports `--batch-exact-scalar` (Track-2 M=8 MPP merge) and
              no explicit `--ref-flags` are given, the reference automatically uses it;
              before the merge the run is reported as SKIPPED (rc 0) unless
              `--require-ref-flag` is passed.

Examples:
  # v2 default decode vs v2 scalar-exact reference (after Track-2 merge):
  python3 scripts/audit_wave8_quality.py batch --model models/bonsai-2.5-27b-v2.bq35 \
      --batches 4,8 --prompt-length 512 --max-new 16 --out .research/w8_quality_batch.json

  # W8A8 prefill vs FP16 prefill (v1 model; note the = form for flag-valued args):
  python3 scripts/audit_wave8_quality.py logits --model models/bonsai-2.5-27b.bq35 \
      --ref-flags=--prefill-fp16 --cand-flags= --max-new 32

  # v2 vs v1 FP16 reference on the stored audit prompt set:
  python3 scripts/audit_wave8_quality.py logits \
      --model models/bonsai-2.5-27b-v2.bq35 --ref-model models/bonsai-2.5-27b.bq35 \
      --ref-flags=--prefill-fp16 --prompts .research/w8a8_audit_prompts.json

Quality gate (optional thresholds; e.g. hardware-MMA lm_head target):
  --max-nrmse 0.0035 --min-top1 10 --min-greedy-rate 1.0
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import audit_w8a8_quality as aw  # noqa: E402  (reuse logits_metrics/greedy_compare/load_logits)

BIN = ROOT / "build" / "bonsai2_llm"
V1 = ROOT / "models" / "bonsai-2.5-27b.bq35"
V2 = pathlib.Path(os.environ.get(
    "BONSAI_V2_MODEL", str(ROOT.parent / "w3_base243" / "w3_v2_model.bq35")))
MTP = ROOT / "models" / "bonsai-2.5-27b-mtp.bm2"
DEFAULT_VOCAB = 248320

SLOT_RE = re.compile(
    r"^SLOT (\d+) SLOTID (\d+) EMIT (\d+) DECODE_MS ([0-9.]+) PREFILL_MS ([0-9.]+) TOKENS ?(.*)$")
STATS_RE = re.compile(r"^BATCH_STATS (.*)$")
NUM_RE = re.compile(r"^-?[0-9.]+$")


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def lcg(n: int, seed: int) -> list[int]:
    out = []
    x = (seed * 7919 + 12345) & 0x7FFFFFFF
    for i in range(n):
        x = (x * 1103515245 + 12345 + i * 977) & 0x7FFFFFFF
        out.append((x % 50000) + 100)
    return out


def parse_env(s: str | None) -> dict:
    out = {}
    if not s:
        return out
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"bad env entry {part!r} (expected KEY=VAL)")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def flags(s: str | None) -> list[str]:
    return shlex.split(s) if s else []


def binary_has_flag(flag: str) -> bool:
    try:
        return flag.encode() in BIN.read_bytes()
    except OSError:
        return False


def load_prompts(args) -> tuple[list[dict], int]:
    if args.prompts:
        p = pathlib.Path(args.prompts)
        if not p.is_absolute():
            p = ROOT / p
        payload = json.loads(p.read_text())
        vocab = int(payload.get("model_vocab_size", args.vocab))
        prompts = []
        for pr in payload["prompts"]:
            ids = pr.get("token_ids") or pr.get("ids") or pr.get("prompt")
            if not ids:
                continue
            prompts.append({"id": pr.get("id", f"p{len(prompts)}"), "token_ids": list(ids)})
        if args.only:
            wanted = {s.strip() for s in args.only.split(",") if s.strip()}
            prompts = [p for p in prompts if p["id"] in wanted]
        return prompts, vocab
    prompts = [{"id": f"w8_lcg_{k}", "token_ids": lcg(args.prompt_length, k + 1)}
               for k in range(args.num_prompts)]
    return prompts, args.vocab


def run_cli(model: pathlib.Path, ids: list[int], max_new: int, max_seq: int,
            extra_flags: list[str], env_extra: dict, dump_logits: pathlib.Path | None,
            timeout: float) -> dict:
    cmd = [str(BIN), "--model", str(model), "--prompt-ids", ",".join(map(str, ids)),
           "--max-new", str(max_new), "--max-seq", str(max_seq), "--temp", "0"]
    cmd += list(extra_flags)
    if dump_logits is not None:
        cmd += ["--dump-logits", str(dump_logits)]
    env = os.environ.copy()
    env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       timeout=timeout, env=env)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"bonsai2_llm failed rc={p.returncode} flags={extra_flags}\n"
                           f"stderr:\n{p.stderr[-3000:]}")
    toks = aw.parse_token_line(p.stdout)
    metrics = aw.parse_stderr_metrics(p.stderr)
    metrics["wall_s"] = wall
    metrics["tokens"] = toks
    return metrics


def mode_logits(args) -> int:
    prompts, vocab = load_prompts(args)
    model = args.model if args.model else (V2 if V2.exists() else V1)
    ref_model = args.ref_model if args.ref_model else model
    ref_flags = flags(args.ref_flags)
    cand_flags = flags(args.cand_flags)
    ref_env = parse_env(args.ref_env)
    cand_env = parse_env(args.cand_env)
    results = {"track": "W8_quality_logits", "timestamp": now_iso(),
               "binary": str(BIN), "model": str(model), "ref_model": str(ref_model),
               "ref_flags": ref_flags, "cand_flags": cand_flags,
               "ref_env": ref_env, "cand_env": cand_env,
               "max_new": args.max_new, "max_seq": args.max_seq, "prompts": []}
    print(f"=== W8 quality audit (logits) ref={ref_flags}@{pathlib.Path(ref_model).name} "
          f"vs cand={cand_flags}@{pathlib.Path(model).name} vocab={vocab} ===")
    print(f"{'prompt':18s} {'P':>5s} {'NRMSE':>9s} {'maxAbs':>9s} {'cos':>10s} "
          f"{'top1':>4s} {'top5':>5s} {'greedy':>7s}")
    tmpdir = tempfile.mkdtemp(prefix="w8_qual_")
    all_ok = True
    nrmse_list, maxabs_list, greedy_matches, greedy_total = [], [], 0, 0
    top1_ok = 0
    for pr in prompts:
        ids = pr["token_ids"]
        ref_logit_path = pathlib.Path(tmpdir) / f"{pr['id']}_ref.bin"
        cand_logit_path = pathlib.Path(tmpdir) / f"{pr['id']}_cand.bin"
        try:
            run_cli(ref_model, ids, 1, args.max_seq, ref_flags, ref_env, ref_logit_path, args.timeout)
            run_cli(model, ids, 1, args.max_seq, cand_flags, cand_env, cand_logit_path, args.timeout)
            ref_logits = aw.load_logits(ref_logit_path, vocab)
            cand_logits = aw.load_logits(cand_logit_path, vocab)
            lm = aw.logits_metrics(cand_logits, ref_logits, vocab)
            gr = None
            if args.max_new > 1:
                ref_g = run_cli(ref_model, ids, args.max_new, args.max_seq, ref_flags,
                                ref_env, None, args.timeout)
                cand_g = run_cli(model, ids, args.max_new, args.max_seq, cand_flags,
                                 cand_env, None, args.timeout)
                gr = aw.greedy_compare(cand_g["tokens"], ref_g["tokens"], args.max_new)
            row = {"id": pr["id"], "num_tokens": len(ids), "logits": lm, "greedy": gr}
            results["prompts"].append(row)
            gm = f"{gr['matching_count']:2d}/{gr['max_new']:2d}" if gr else "n/a"
            print(f"{pr['id']:18s} {len(ids):5d} {lm['nrmse']:9.6f} {lm['max_abs_err']:9.4f} "
                  f"{lm['cosine']:10.8f} {'OK' if lm['top1_agree'] else 'NO':>4s} "
                  f"{lm['top5_overlap']}/5 {gm:>7s}", flush=True)
            nrmse_list.append(lm["nrmse"])
            maxabs_list.append(lm["max_abs_err"])
            if lm["top1_agree"]:
                top1_ok += 1
            if gr:
                greedy_matches += gr["matching_count"]
                greedy_total += gr["max_new"]
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {pr['id']}: {type(exc).__name__}: {exc}")
            all_ok = False
    if nrmse_list:
        print(f"\nSummary: NRMSE {min(nrmse_list):.6f}..{max(nrmse_list):.6f} | "
              f"maxAbs {min(maxabs_list):.4f}..{max(maxabs_list):.4f} | "
              f"top1 {top1_ok}/{len(nrmse_list)} | greedy "
              f"{greedy_matches}/{greedy_total if greedy_total else 'n/a'}")
    if args.max_nrmse is not None and nrmse_list and max(nrmse_list) > args.max_nrmse:
        print(f"FAIL NRMSE {max(nrmse_list):.6f} > {args.max_nrmse}")
        all_ok = False
    if args.min_top1 is not None and top1_ok < args.min_top1:
        print(f"FAIL top-1 agreement {top1_ok} < {args.min_top1}")
        all_ok = False
    if args.min_greedy_rate is not None and greedy_total:
        rate = greedy_matches / greedy_total
        if rate < args.min_greedy_rate:
            print(f"FAIL greedy rate {rate:.4f} < {args.min_greedy_rate}")
            all_ok = False
    results["pass"] = all_ok
    if args.out:
        outp = pathlib.Path(args.out)
        if not outp.is_absolute():
            outp = ROOT / outp
        outp.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Results JSON: {outp}")
    print(f"\nLOGITS_QUALITY_RESULT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def parse_batch(stdout: str) -> tuple[dict[int, list[int]], dict]:
    slots: dict[int, list[int]] = {}
    stats: dict = {}
    for ln in stdout.splitlines():
        m = SLOT_RE.match(ln.strip())
        if m:
            toks = [int(x) for x in m.group(6).split(",")] if m.group(6).strip() else []
            slots[int(m.group(1))] = toks
        m2 = STATS_RE.match(ln.strip())
        if m2:
            for tok in m2.group(1).split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    stats[k] = float(v) if NUM_RE.match(v) else v
    return slots, stats


def run_batch(model: pathlib.Path, prompts: list[list[int]], max_new: int, slots: int,
              max_seq: int, prefill_chunk: int, extra_flags: list[str], env_extra: dict,
              timeout: float) -> dict:
    lines = [f"{','.join(map(str, p))} {max_new} 0 0" for p in prompts]
    fd, path = tempfile.mkstemp(prefix="w8_qual_spec_", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines) + "\n")
        cmd = [str(BIN), "--model", str(model), "--batch-spec", path,
               "--batch-slots", str(slots), "--max-seq", str(max_seq),
               "--prefill-chunk", str(prefill_chunk), "--temp", "0"] + list(extra_flags)
        env = os.environ.copy()
        env.update(env_extra)
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                           timeout=timeout, env=env)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    slots_out, stats = parse_batch(p.stdout)
    return {"rc": p.returncode, "slots": slots_out, "stats": stats, "stderr": p.stderr}


def mode_batch(args) -> int:
    model = args.model if args.model else (V2 if V2.exists() else V1)
    ref_flags = flags(args.ref_flags)
    cand_flags = flags(args.cand_flags)
    ref_env = parse_env(args.ref_env)
    cand_env = parse_env(args.cand_env)
    ref_is_explicit = bool(ref_flags or ref_env)
    skipped = False
    if not ref_is_explicit and args.auto_scalar_ref:
        if binary_has_flag("--batch-exact-scalar"):
            ref_flags = ["--batch-exact-scalar"]
            print("NOTE: auto reference = --batch-exact-scalar (scalar-exact M=4/6/8 path)")
        else:
            print("NOTE: binary has no --batch-exact-scalar; reference flags empty "
                  "(self-consistency sanity only). " + ("FAIL" if args.require_ref_flag else ""))
            if args.require_ref_flag:
                return 1
            skipped = True
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    results = {"track": "W8_quality_batch", "timestamp": now_iso(), "binary": str(BIN),
               "model": str(model), "ref_flags": ref_flags, "cand_flags": cand_flags,
               "ref_env": ref_env, "cand_env": cand_env, "skipped": skipped,
               "max_new": args.max_new, "batches": {}}
    overall = True
    max_new = args.max_new
    for B in batches:
        slots = max(4, B)
        max_seq = args.prompt_length + max_new + 512
        prompts = [lcg(args.prompt_length, 1 + k) for k in range(B)]
        ref = run_batch(model, prompts, max_new, slots, max_seq, args.prefill_chunk,
                        ref_flags, ref_env, args.timeout)
        cand = run_batch(model, prompts, max_new, slots, max_seq, args.prefill_chunk,
                         cand_flags, cand_env, args.timeout)
        ok = True
        if ref["rc"] != 0 or cand["rc"] != 0:
            print(f"FAIL batch B={B}: ref rc={ref['rc']} cand rc={cand['rc']} "
                  f"err={cand['stderr'][-400:]}")
            ok = False
        exact_slots = 0
        first_diffs = {}
        matching_tokens = 0
        total_tokens = 0
        for i in range(B):
            r = ref["slots"].get(i, [])
            c = cand["slots"].get(i, [])
            if r and c and r == c:
                exact_slots += 1
            else:
                diff = next((k for k, (a, b) in enumerate(zip(c, r)) if a != b),
                            min(len(c), len(r)))
                first_diffs[i] = {"len_cand": len(c), "len_ref": len(r), "first_diff": diff,
                                  "cand": c[max(0, diff - 1):diff + 3],
                                  "ref": r[max(0, diff - 1):diff + 3]}
                ok = False
            m = sum(1 for a, b in zip(r, c) if a == b)
            matching_tokens += m
            total_tokens += max(len(r), len(c))
        rs, cs = ref["stats"], cand["stats"]
        rs_tok = rs.get("decode_tok_s", 0.0)
        cs_tok = cs.get("decode_tok_s", 0.0)
        spd = (cs_tok / rs_tok) if rs_tok else 0.0
        print(f"{'PASS' if ok else 'FAIL'} batch B={B}: exact slots {exact_slots}/{B} | "
              f"token agreement {matching_tokens}/{total_tokens} | "
              f"decode_tok_s ref={rs_tok:.2f} cand={cs_tok:.2f} speedup={spd:.3f}x | "
              f"max_b ref={int(rs.get('max_b',0))} cand={int(cs.get('max_b',0))}")
        if first_diffs:
            print(f"  first_diffs: {json.dumps(first_diffs)}")
        results["batches"][str(B)] = {
            "exact_slots": exact_slots, "slot_count": B,
            "matching_tokens": matching_tokens, "total_tokens": total_tokens,
            "ref_decode_tok_s": rs_tok, "cand_decode_tok_s": cs_tok, "speedup": spd,
            "pass": ok, "first_diffs": first_diffs,
        }
        overall = overall and ok
    results["pass"] = overall
    if args.out:
        outp = pathlib.Path(args.out)
        if not outp.is_absolute():
            outp = ROOT / outp
        outp.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Results JSON: {outp}")
    if skipped:
        print("\nBATCH_QUALITY_RESULT: SKIPPED (no reference flag available; rerun after "
              "--batch-exact-scalar merge)")
        return 0
    print(f"\nBATCH_QUALITY_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


def main() -> int:
    global BIN
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="logits", choices=["logits", "batch"])
    ap.add_argument("--binary", type=pathlib.Path, default=BIN)
    ap.add_argument("--model", type=pathlib.Path, default=None)
    ap.add_argument("--ref-model", type=pathlib.Path, default=None)
    ap.add_argument("--ref-flags", default="")
    ap.add_argument("--cand-flags", default="")
    ap.add_argument("--ref-env", default="")
    ap.add_argument("--cand-env", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    ap.add_argument("--prompt-length", type=int, default=512)
    ap.add_argument("--num-prompts", type=int, default=10)
    ap.add_argument("--batches", default="4,8")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=6144)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-nrmse", type=float, default=None)
    ap.add_argument("--min-top1", type=int, default=None)
    ap.add_argument("--min-greedy-rate", type=float, default=None)
    ap.add_argument("--auto-scalar-ref", dest="auto_scalar_ref", action="store_true", default=True)
    ap.add_argument("--no-auto-scalar-ref", dest="auto_scalar_ref", action="store_false")
    ap.add_argument("--require-ref-flag", action="store_true")
    args = ap.parse_args()
    BIN = args.binary if args.binary.is_absolute() else (ROOT / args.binary)
    if args.model is None:
        args.model = V2 if V2.exists() else V1
    elif not args.model.is_absolute():
        args.model = ROOT / args.model
    if args.ref_model is not None and not args.ref_model.is_absolute():
        args.ref_model = ROOT / args.ref_model
    if not BIN.exists():
        raise SystemExit(f"Engine binary not found: {BIN} (run ./scripts/quiet_build.sh)")
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    if args.mode == "logits":
        return mode_logits(args)
    return mode_batch(args)


if __name__ == "__main__":
    sys.exit(main())
