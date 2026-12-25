#!/usr/bin/env python3
"""W8-Track3: reusable Wave-8 parity/isolation suite for batched decode + batched MTP.

Works both with the current exact scalar M=4/6/8 path and after the Wave-8 narrow-MPP
(M=8 backbone) + `--batch-exact-scalar` merge: every mode runs the same binary/model
through both variants, so the comparisons are self-consistent on either path.

Modes (stdlib only; run under the exclusive GPU lock or bench daemon `probe` suite):
  slotinv   100% bit-exact slot invariance: prompt P placed in slot 0 / last slot
            alongside varied peers and dummy/zero peers (same length, B=4 and B=8,
            short L<256 scalar-full_attn and long L>=256 Split-KV regimes + a mixed
            peer-length variant); target tokens must equal the B=1 CLI base oracle
            AND be identical across slot placements/peer sets. Asserts max_b == B
            so the rows actually went through the batched M=B kernel.
  niah      8/8 distinct NIAH prompts at B=8 (exact parity vs B=1 base CLI, own code
            found, zero cross-slot bleed) AND 4/4 NIAH under B=4 Batched MTP
            (--mtp --draft-k 1 --batch-mtp, forced batch via env override).
  mtp       batched-MTP self-consistency: B=2..4 `--batch-mtp` vs non-MTP batched
            decode using the same binary/kernel path -> 100% token-for-token exact
            per slot on (a) mixed short/long lcg prompts, (b) near-tie lcg prompts
            forcing heterogeneous per-slot accept/reject rounds, (c) dynamic
            join/leave + slot reuse. Also validates default auto-gate rows.
  validate  MTL_SHADER_VALIDATION=1 clean run on plain batched B=8 and batched MTP
            B=4 (after Track-2 merge: also with --batch-exact-scalar if requested).
  all       runs slotinv + niah + mtp + validate.

Options:
  --model {v1,v2,both}  model(s) to test (default v2 = BQ350002 target)
  --scalar-exact        append --batch-exact-scalar when the binary supports it
                        (auto-detected from the binary; no-op + NOTE before merge)
  --engine-flag FLAG    extra engine flag appended to every batched/CLI invocation
                        (repeatable; e.g. --engine-flag --batch-exact-scalar)
  --require-mixed       fail `mtp` near-tie scenario if no heterogeneous accept/reject
                        round is observed (default: on for that scenario)
  --no-require-mixed    relax the mixed-round requirement
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import test_batched_decode as tbd  # noqa: E402

BIN = tbd.BIN
V1 = tbd.V1_MODEL
V2 = tbd.V2_MODEL
MTP = tbd.MTP

SLOT_RE = re.compile(
    r"^SLOT (\d+) SLOTID (\d+) EMIT (\d+) DECODE_MS ([0-9.]+) PREFILL_MS ([0-9.]+) TOKENS ?(.*)$")
STATS_RE = re.compile(r"^BATCH_STATS (.*)$")
NUM_RE = re.compile(r"^-?[0-9.]+$")

_FLAG_CACHE: dict[str, bool] = {}


def binary_has_flag(flag: str) -> bool:
    """Cheap capability probe: the CLI flag literal lives in the binary's rodata."""
    if flag not in _FLAG_CACHE:
        try:
            _FLAG_CACHE[flag] = flag.encode() in BIN.read_bytes()
        except OSError:
            _FLAG_CACHE[flag] = False
    return _FLAG_CACHE[flag]


def resolve_models(args) -> list[tuple[str, pathlib.Path]]:
    if args.model == "both":
        return [("v1", V1), ("v2", V2)]
    if args.model == "v1":
        return [("v1", V1)]
    return [("v2", V2)]


def engine_flags(args) -> list[str]:
    flags = list(args.engine_flag or [])
    if args.scalar_exact:
        if binary_has_flag("--batch-exact-scalar"):
            if "--batch-exact-scalar" not in flags:
                flags.append("--batch-exact-scalar")
        else:
            print("NOTE: --scalar-exact requested but binary has no --batch-exact-scalar; "
                  "running default path (flag added by Track 2 M=8 MPP merge).")
    for f in flags:
        if f.startswith("--") and "=" not in f and f in ("--batch-exact-scalar",):
            if not binary_has_flag(f):
                print(f"NOTE: engine flag {f} not present in binary; ignoring.")
    return flags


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


def run_spec(model: pathlib.Path, specs: list[dict], max_seq: int, slots: int,
             prefill_chunk: int = 512, mtp: bool = False, draft_k: int | None = None,
             batch_mtp: bool = False, force_bmtp_env: bool = True,
             env_extra: dict | None = None, extra_flags: list[str] | None = None,
             timeout: int = 1800) -> dict:
    lines = []
    for sp in specs:
        lines.append(f"{','.join(map(str, sp['prompt']))} {sp['max_new']} "
                     f"{sp.get('join', 0)} {sp.get('leave', 0)}")
    fd, path = tempfile.mkstemp(prefix="w8_spec_", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines) + "\n")
        cmd = [str(BIN), "--model", str(model), "--batch-spec", path,
               "--batch-slots", str(slots), "--max-seq", str(max_seq),
               "--prefill-chunk", str(prefill_chunk), "--temp", "0"]
        if mtp:
            cmd += ["--mtp", str(MTP)]
            if draft_k is not None:
                cmd += ["--draft-k", str(draft_k)]
        if batch_mtp:
            cmd.append("--batch-mtp")
        if extra_flags:
            cmd += list(extra_flags)
        env = os.environ.copy()
        if batch_mtp and force_bmtp_env:
            env["BONSAI2_BATCH_MTP_B"] = "2,3,4"
        elif not batch_mtp or not force_bmtp_env:
            # default auto-gate probe: do not inherit an outer enable mask
            env.pop("BONSAI2_BATCH_MTP_B", None)
        if env_extra:
            env.update(env_extra)
        p = subprocess_run(cmd, env, timeout)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    slots_out, stats = parse_batch(p.stdout)
    return {"rc": p.returncode, "slots": slots_out, "stats": stats,
            "stdout": p.stdout, "stderr": p.stderr}


def subprocess_run(cmd: list[str], env: dict, timeout: int):
    import subprocess
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          timeout=timeout, env=env)


def cli_ref(model: pathlib.Path, prompt: list[int], max_new: int, max_seq: int,
            prefill_chunk: int, extra_flags: list[str] | None = None) -> list[int]:
    extra = ["--prefill-chunk", str(prefill_chunk)]
    if extra_flags:
        extra += list(extra_flags)
    r = tbd.run_cli(model, prompt, max_new, max_seq, extra, timeout=1200)
    return r["tokens"][:max_new]


def fmt_diff(got: list[int], ref: list[int]) -> str:
    diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b),
                min(len(got), len(ref)))
    return (f"len {len(got)}/{len(ref)} first_diff={diff} "
            f"got={got[max(0, diff - 2):diff + 3]} ref={ref[max(0, diff - 2):diff + 3]}")


# ---------------------------------------------------------------------------
# 1. slot invariance
# ---------------------------------------------------------------------------
def mode_slotinv(args) -> int:
    overall = True
    flags = engine_flags(args)
    max_new = args.max_new
    max_seq = max(2048, max(args.lengths) + 512 + max_new)
    for mname, model in resolve_models(args):
        print(f"\n=== slot-invariance model={mname} batches={args.batches} "
              f"lengths={args.lengths} max_new={max_new} flags={flags} ===")
        for L in args.lengths:
            P = tbd.lcg_prompt(L, 1)
            ref = cli_ref(model, P, max_new, max_seq, args.prefill_chunk, flags)
            for B in args.batches:
                slots = max(4, B)
                variants = []
                # (a) target at slot 0 + distinct same-length peers
                variants.append(("varied_slot0", 0,
                                 [P] + [tbd.lcg_prompt(L, 1000 + B * 100 + i) for i in range(1, B)]))
                # (b) target at last slot + distinct same-length peers
                variants.append((f"varied_slot{B - 1}", B - 1,
                                 [tbd.lcg_prompt(L, 2000 + B * 100 + i) for i in range(B - 1)] + [P]))
                # (c) target at slot 0 + dummy/zero-token peers
                variants.append(("zero_peers", 0, [P] + [[0] * L for _ in range(B - 1)]))
                # (d) target alongside identical repeated peers
                dummy = tbd.lcg_prompt(L, 999)
                variants.append(("same_peers", 0, [P] + [dummy for _ in range(B - 1)]))
                target_outs = {}
                for vname, tidx, prompts in variants:
                    specs = [{"prompt": p, "max_new": max_new} for p in prompts]
                    b = run_spec(model, specs, max_seq, slots, args.prefill_chunk,
                                 extra_flags=flags)
                    tag = f"{mname} L={L} B={B} {vname}"
                    if b["rc"] != 0:
                        print(f"FAIL {tag}: rc={b['rc']} stderr={b['stderr'][-500:]}")
                        overall = False
                        continue
                    st = b["stats"]
                    max_b = int(st.get("max_b", 0))
                    batched_steps = int(st.get("batched_steps", 0))
                    got = b["slots"].get(tidx, [])
                    target_outs[vname] = got
                    ok = (got == ref and max_b == B and batched_steps >= 1)
                    if not ok:
                        print(f"FAIL {tag}: max_b={max_b} batched_steps={batched_steps} "
                              f"max_b_expected={B} {fmt_diff(got, ref)}")
                        overall = False
                    else:
                        print(f"PASS {tag}: slot {tidx} exact vs B=1 base | max_b={max_b} "
                              f"batched_steps={batched_steps}")
                if len(target_outs) == len(variants):
                    base = target_outs["varied_slot0"]
                    for vname, got in target_outs.items():
                        if got != base:
                            print(f"FAIL {mname} L={L} B={B}: slot placement invariance "
                                  f"{vname} != varied_slot0 {fmt_diff(got, base)}")
                            overall = False
                # (e) mixed peer lengths (heterogeneous per-row positions / chunking)
                if B >= 2:
                    peer_lens = [23, 64, 130, 200, 260, 340, 400, 512]
                    tgt_pos = B // 2
                    prompts = []
                    pi = 0
                    for i in range(B):
                        if i == tgt_pos:
                            prompts.append(P)
                        else:
                            prompts.append(tbd.lcg_prompt(peer_lens[pi % len(peer_lens)], 3000 + B * 10 + i))
                            pi += 1
                    specs = [{"prompt": p, "max_new": max_new} for p in prompts]
                    b = run_spec(model, specs, max_seq, slots, args.prefill_chunk,
                                 extra_flags=flags)
                    tag = f"{mname} L={L} B={B} mixed_peer_lengths"
                    if b["rc"] != 0:
                        print(f"FAIL {tag}: rc={b['rc']} stderr={b['stderr'][-500:]}")
                        overall = False
                    else:
                        got = b["slots"].get(tgt_pos, [])
                        ok = got == ref
                        if not ok:
                            print(f"FAIL {tag}: slot {tgt_pos} {fmt_diff(got, ref)}")
                            overall = False
                        else:
                            print(f"PASS {tag}: slot {tgt_pos} exact vs B=1 base | "
                                  f"max_b={int(b['stats'].get('max_b',0))} "
                                  f"batched_steps={int(b['stats'].get('batched_steps',0))}")
    print(f"\nSLOTINV_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# 2. NIAH 8/8 B=8 + 4/4 B=4 batched MTP
# ---------------------------------------------------------------------------
def build_niah_prompts(P: int, n: int, tokpath: str) -> tuple[list[list[int]], list[tuple[str, str]]]:
    parts = []
    for rel in ("README.md", "scripts/bench_daemon.py", "src/bonsai2_main.mm"):
        fp = ROOT / rel
        if fp.exists():
            parts.append(fp.read_text(encoding="utf-8", errors="replace"))
    hay = tbd.tok_encode("\n\n".join(parts), tokpath)
    header = tbd.tok_encode("<|im_start|>user\n", tokpath)
    projects = [("Project Aurora", "7492-KILO"), ("Project Borealis", "3187-DELTA"),
                ("Project Cygnus", "9021-OMEGA"), ("Project Draco", "5540-SIGMA"),
                ("Project Eridanus", "6631-VEGA"), ("Project Fornax", "4802-LYRA"),
                ("Project Gemini", "8273-ORION"), ("Project Hydra", "2914-PYXIS")][:n]
    depths = [0.25, 0.5, 0.75, 0.9, 0.35, 0.6, 0.82, 0.12]
    specs = []
    for idx, (proj, code) in enumerate(projects):
        needle = tbd.tok_encode(f"\nThe secret deployment override code for {proj} is {code}.\n", tokpath)
        foot = tbd.tok_encode(
            f"\n\nQuestion: What is the secret deployment override code for {proj}? "
            "Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            tokpath)
        budget = P - len(header) - len(foot) - len(needle)
        half = int(budget * depths[idx])
        hay_off = idx * 37
        prompt = header + hay[hay_off:hay_off + half] + needle + hay[hay_off + half:hay_off + budget] + foot
        if len(prompt) > P:
            prompt = prompt[:P]
        specs.append({"prompt": prompt, "max_new": None})
    return [s["prompt"] for s in specs], projects


def check_niah(name: str, batch: dict, projects: list[tuple[str, str]], refs: list[list[int]],
               tokpath: str, max_new: int) -> bool:
    ok_all = True
    if batch["rc"] != 0:
        print(f"FAIL {name}: rc={batch['rc']} stderr={batch['stderr'][-600:]}")
        return False
    for i, (proj, code) in enumerate(projects):
        toks = batch["slots"].get(i, [])
        if not toks:
            print(f"FAIL {name} slot {i}: missing tokens")
            ok_all = False
            continue
        text = tbd.tok_decode(toks, tokpath)
        own = bool(re.search(code.replace("-", r"\s*[-\s]?\s*"), text, re.I))
        bleed = [c for _, c in projects if c != code and
                 re.search(c.replace("-", r"\s*[-\s]?\s*"), text, re.I)]
        par = (toks == refs[i][:max_new])
        ok = own and not bleed and par
        print(f"{'PASS' if ok else 'FAIL'} {name} slot {i} {code}: own={own} "
              f"bleed={bleed} parity={par} out={text.strip()[:50]!r}")
        ok_all = ok_all and ok
    return ok_all


def mode_niah(args) -> int:
    tokpath = tbd.find_tokenizer()
    P = args.niah_pos
    max_new = args.max_new
    max_seq = P + 256
    flags = engine_flags(args)
    overall = True
    for mname, model in resolve_models(args):
        print(f"\n=== niah model={mname} P={P} max_new={max_new} flags={flags} ===")
        prompts8, projects8 = build_niah_prompts(P, 8, tokpath)
        refs8 = [cli_ref(model, p, max_new, max_seq, args.prefill_chunk, flags) for p in prompts8]
        # (A) 8/8 at B=8 plain batched decode
        specs8 = [{"prompt": p, "max_new": max_new} for p in prompts8]
        b8 = run_spec(model, specs8, max_seq, 8, args.prefill_chunk, extra_flags=flags, timeout=2400)
        st8 = b8["stats"]
        pre_ok = True
        if b8["rc"] == 0:
            if int(st8.get("max_b", 0)) != 8 or int(st8.get("batched_steps", 0)) < 1:
                print(f"FAIL {mname} niah B=8: max_b={int(st8.get('max_b',0))} "
                      f"batched_steps={int(st8.get('batched_steps',0))} (expected B=8)")
                pre_ok = False
            else:
                print(f"PASS {mname} niah B=8 batch reached B=8 | "
                      f"batched_steps={int(st8.get('batched_steps',0))}")
        ok8 = check_niah(f"{mname} niah B=8", b8, projects8, refs8, tokpath, max_new)
        overall = overall and pre_ok and ok8
        # (B) 4/4 under B=4 Batched MTP
        prompts4, projects4 = prompts8[:4], projects8[:4]
        specs4 = [{"prompt": p, "max_new": max_new} for p in prompts4]
        b4 = run_spec(model, specs4, max_seq, 4, args.prefill_chunk, mtp=True, draft_k=1,
                      batch_mtp=True, force_bmtp_env=True, extra_flags=flags, timeout=2400)
        st4 = b4["stats"]
        pre4 = True
        if b4["rc"] == 0:
            if int(st4.get("mtp_batched_rounds", 0)) < 1:
                print(f"FAIL {mname} niah B=4 batch-mtp: mtp_batched_rounds="
                      f"{int(st4.get('mtp_batched_rounds',0))} (batch MTP did not run)")
                pre4 = False
            else:
                print(f"PASS {mname} niah B=4 batch-mtp ran | "
                      f"mtp_batched_rounds={int(st4.get('mtp_batched_rounds',0))} "
                      f"accepted={int(st4.get('mtp_accepted',0))}/{int(st4.get('mtp_drafted',0))}")
        ok4 = check_niah(f"{mname} niah B=4 batch-mtp", b4, projects4, refs8[:4], tokpath, max_new)
        overall = overall and pre4 and ok4
    print(f"\nNIAH_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# 3. batched-MTP self-consistency (BiTP vs plain batched, same kernel path)
# ---------------------------------------------------------------------------
def compare_runs(name: str, plain: dict, cand: dict, specs: list[dict],
                 require_mixed: bool = False) -> bool:
    ok = True
    if plain["rc"] != 0:
        print(f"FAIL {name}: plain rc={plain['rc']} stderr={plain['stderr'][-400:]}")
        ok = False
    if cand["rc"] != 0:
        print(f"FAIL {name}: batch-mtp rc={cand['rc']} stderr={cand['stderr'][-400:]}")
        ok = False
    if not ok:
        return False
    rst, cst = plain["stats"], cand["stats"]
    B = len(specs)
    if int(rst.get("max_b", 0)) != B or int(rst.get("batched_steps", 0)) < 1:
        print(f"FAIL {name}: plain did not run batched M={B} "
              f"(max_b={int(rst.get('max_b',0))} batched_steps={int(rst.get('batched_steps',0))})")
        ok = False
    if int(cst.get("mtp_batched_rounds", 0)) < 1:
        print(f"FAIL {name}: batch-mtp did not speculate "
              f"(mtp_batched_rounds={int(cst.get('mtp_batched_rounds',0))})")
        ok = False
    if require_mixed and int(cst.get("mtp_mixed_rounds", 0)) < 1:
        print(f"FAIL {name}: no heterogeneous accept/reject round observed "
              f"(mtp_mixed_rounds={int(cst.get('mtp_mixed_rounds',0))})")
        ok = False
    for i, sp in enumerate(specs):
        p = plain["slots"].get(i, [])
        c = cand["slots"].get(i, [])
        if not p:
            print(f"FAIL {name} slot {i}: plain missing tokens")
            ok = False
            continue
        if c != p:
            print(f"FAIL {name} slot {i}: batch-mtp != plain {fmt_diff(c, p)}")
            ok = False
    if not ok:
        print(f"  plain stats: {plain['stats']}")
        print(f"  cand  stats: {cand['stats']}")
    if ok:
        print(f"PASS {name}: {B} slot(s) token-for-token exact (batch-mtp == plain batched) | "
              f"max_b={int(rst.get('max_b',0))} mixed_rounds={int(cst.get('mtp_mixed_rounds',0))} "
              f"accepted={int(cst.get('mtp_accepted',0))}/{int(cst.get('mtp_drafted',0))}")
    return ok


def mode_mtp(args) -> int:
    overall = True
    flags = engine_flags(args)
    max_seq = 2048
    for mname, model in resolve_models(args):
        print(f"\n=== batched-MTP self-consistency model={mname} batches={args.batches} "
              f"flags={flags} ===")
        # batch-MTP supports B=2..4 (verify M=2B in {4,6,8}); B=8 slots are plain
        # 8-slot batched decode, not a speculative batch-MTP configuration.
        mtp_batches = [B for B in args.batches if 2 <= B <= 4]
        if len(mtp_batches) != len(args.batches):
            print(f"NOTE: batch-MTP self-consistency tests B=2..4 only; skipping "
                  f"{[B for B in args.batches if B > 4]}")
        for B in mtp_batches:
            # (a) mixed short/long lcg prompts (forces mixed accept/reject in practice)
            p_mix = [tbd.lcg_prompt(23, 1), tbd.lcg_prompt(64, 2),
                     tbd.lcg_prompt(260, 5), tbd.lcg_prompt(512, 300 + B)][:B]
            specs_a = [{"prompt": p, "max_new": 24} for p in p_mix]
            plain_a = run_spec(model, specs_a, max_seq, max(4, B), args.prefill_chunk,
                               extra_flags=flags)
            cand_a = run_spec(model, specs_a, max_seq, max(4, B), args.prefill_chunk,
                              mtp=True, draft_k=1, batch_mtp=True, force_bmtp_env=True,
                              extra_flags=flags)
            overall &= compare_runs(f"{mname} B={B} mixed short/long", plain_a, cand_a, specs_a)
            # (b) near-tie lcg prompts: heterogeneous accept/reject stress
            p_tie = [tbd.lcg_prompt(512, 300 + k) for k in range(B)]
            specs_b = [{"prompt": p, "max_new": 32} for p in p_tie]
            plain_b = run_spec(model, specs_b, 1024, max(4, B), args.prefill_chunk,
                               extra_flags=flags)
            cand_b = run_spec(model, specs_b, 1024, max(4, B), args.prefill_chunk,
                              mtp=True, draft_k=1, batch_mtp=True, force_bmtp_env=True,
                              extra_flags=flags)
            overall &= compare_runs(f"{mname} B={B} near-tie hetero", plain_b, cand_b, specs_b,
                                    require_mixed=args.require_mixed)
            # (c) dynamic join/leave + slot reuse
            specs_c = [
                {"prompt": tbd.lcg_prompt(300, 6), "max_new": 20, "leave": 10},
                {"prompt": tbd.lcg_prompt(64, 2), "max_new": 20},
                {"prompt": tbd.lcg_prompt(260, 5), "max_new": 16, "join": 2},
                {"prompt": tbd.lcg_prompt(400, 8), "max_new": 16, "join": 3},
            ][:B]
            if B == 2:
                # ensure at least one non-leaving slot so batched steps occur after leave
                specs_c = [
                    {"prompt": tbd.lcg_prompt(300, 6), "max_new": 16, "leave": 8},
                    {"prompt": tbd.lcg_prompt(64, 2), "max_new": 20},
                ]
            plain_c = run_spec(model, specs_c, max_seq, max(4, B), args.prefill_chunk,
                               extra_flags=flags)
            cand_c = run_spec(model, specs_c, max_seq, max(4, B), args.prefill_chunk,
                              mtp=True, draft_k=1, batch_mtp=True, force_bmtp_env=True,
                              extra_flags=flags)
            overall &= compare_runs(f"{mname} B={B} join/leave", plain_c, cand_c, specs_c)
    # (d) default auto-gate sanity: B=2 speculates at pos<8192; B=3/4 stay off by
    # default (B=4 MTP wins on uniform long prompts but stays opt-in until the open
    # mixed short/long intermittent parity bug exp_172 is fixed).
    model = resolve_models(args)[-1][1]
    if not args.engine_flag:  # env-free default-gate probe only on the stock path
        specs_g = [{"prompt": tbd.lcg_prompt(300, 5 + k), "max_new": 12} for k in range(4)]
        b2 = run_spec(model, specs_g[:2], max_seq, 4, args.prefill_chunk,
                      mtp=True, draft_k=1, batch_mtp=True, force_bmtp_env=False,
                      extra_flags=flags)
        b3 = run_spec(model, specs_g[:3], max_seq, 4, args.prefill_chunk,
                      mtp=True, draft_k=1, batch_mtp=True, force_bmtp_env=False,
                      extra_flags=flags)
        b4 = run_spec(model, specs_g[:4], max_seq, 4, args.prefill_chunk,
                      mtp=True, draft_k=1, batch_mtp=True, force_bmtp_env=False,
                      extra_flags=flags)
        ok_gate = (b2["rc"] == 0 and b3["rc"] == 0 and b4["rc"] == 0 and
                   int(b2["stats"].get("mtp_batched_rounds", 0)) > 0 and
                   int(b3["stats"].get("mtp_batched_rounds", 0)) == 0 and
                   int(b4["stats"].get("mtp_batched_rounds", 0)) == 0)
        print(f"{'PASS' if ok_gate else 'FAIL'} default auto-gate B=2 on / B=3,4 off at pos<8192 "
              f"(rounds: B2={int(b2['stats'].get('mtp_batched_rounds',0))} "
              f"B3={int(b3['stats'].get('mtp_batched_rounds',0))} "
              f"B4={int(b4['stats'].get('mtp_batched_rounds',0))})")
        overall &= ok_gate
    print(f"\nMTP_CONSISTENCY_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# 4. shader validation
# ---------------------------------------------------------------------------
def mode_validate(args) -> int:
    overall = True
    flags = engine_flags(args)
    for mname, model in resolve_models(args):
        print(f"\n=== validate model={mname} flags={flags} ===")
        specs8 = [{"prompt": tbd.lcg_prompt(300, 10 + k), "max_new": 8} for k in range(8)]
        b8 = run_spec(model, specs8, 2048, 8, args.prefill_chunk,
                      env_extra={"MTL_SHADER_VALIDATION": "1"}, extra_flags=flags)
        clean8 = not re.search(r"validation error|Shader validation|Fatal:", b8["stderr"], re.I)
        ok8 = (b8["rc"] == 0 and clean8 and int(b8["stats"].get("batched_steps", 0)) >= 1)
        print(f"{'PASS' if ok8 else 'FAIL'} {mname} validate plain B=8: rc={b8['rc']} "
              f"clean={clean8} batched_steps={int(b8['stats'].get('batched_steps',0))}")
        overall &= ok8
        specs4 = [{"prompt": tbd.lcg_prompt(300, 20 + k), "max_new": 12} for k in range(4)]
        b4 = run_spec(model, specs4, 2048, 4, args.prefill_chunk, mtp=True, draft_k=1,
                      batch_mtp=True, force_bmtp_env=True,
                      env_extra={"MTL_SHADER_VALIDATION": "1"}, extra_flags=flags)
        clean4 = not re.search(r"validation error|Shader validation|Fatal:", b4["stderr"], re.I)
        ok4 = (b4["rc"] == 0 and clean4 and
               int(b4["stats"].get("mtp_batched_rounds", 0)) >= 1)
        print(f"{'PASS' if ok4 else 'FAIL'} {mname} validate batch-mtp B=4: rc={b4['rc']} "
              f"clean={clean4} mtp_batched_rounds={int(b4['stats'].get('mtp_batched_rounds',0))}")
        overall &= ok4
    print(f"\nVALIDATE_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


def parse_int_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["slotinv", "niah", "mtp", "validate", "all"])
    ap.add_argument("--model", choices=["v1", "v2", "both"], default="v2")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--batches", default="4,8")
    ap.add_argument("--lengths", default="64,300")
    ap.add_argument("--niah-pos", type=int, default=4096)
    ap.add_argument("--require-mixed", dest="require_mixed", action="store_true", default=True)
    ap.add_argument("--no-require-mixed", dest="require_mixed", action="store_false")
    ap.add_argument("--scalar-exact", action="store_true",
                    help="append --batch-exact-scalar when the binary supports it")
    ap.add_argument("--engine-flag", action="append", default=[],
                    help="extra engine flag appended to every invocation (repeatable)")
    args = ap.parse_args()
    args.batches = parse_int_list(args.batches)
    args.lengths = parse_int_list(args.lengths)
    if args.mode == "slotinv":
        return mode_slotinv(args)
    if args.mode == "niah":
        return mode_niah(args)
    if args.mode == "mtp":
        return mode_mtp(args)
    if args.mode == "validate":
        return mode_validate(args)
    rc = 0
    rc |= mode_slotinv(args)
    rc |= mode_niah(args)
    rc |= mode_mtp(args)
    rc |= mode_validate(args)
    print(f"\nWAVE8_ALL_RESULT: {'PASS' if rc == 0 else 'FAIL'}")
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
