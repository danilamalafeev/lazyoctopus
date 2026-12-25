#!/usr/bin/env python3
"""W6-T2: verification + benchmark harness for hybrid multi-slot batched decode.

Modes (all run via the single-GPU bench daemon probe; never run bonsai2_llm by hand):
  parity    exact greedy parity: batched B=2..8 (and dynamic join/leave + solo MTP
            hybrid) vs sequential B=1 base greedy, v1 and v2.
  niah      4 or 8 distinct Needle-in-a-Haystack prompts concurrently at B=4/8: each
            slot must find its own needle and no other slot's needle (isolation torture).
  bench     B=1 base / B=1 Adaptive MTP / sequential queue vs batched
            B=2..8 at pos=512,2048,4096,8192 (aggregate + per-slot tok/s).
  v2parity  run the 12 bonai2 parity suites on the v2 model vs parity_cache.json.

No GPU binaries are executed directly by a person: the script is meant to be passed
to the daemon probe suite (`bench_submit.py --suite probe --probe-argv ...`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "build/bonsai2_llm"
V1_MODEL = ROOT / "models/bonsai-2.5-27b.bq35"
V2_MODEL = pathlib.Path(os.environ.get(
    "BONSAI_V2_MODEL", str(ROOT.parent / "w3_base243/w3_v2_model.bq35")))
MTP = ROOT / "models/bonsai-2.5-27b-mtp.bm2"
PARITY_CACHE = ROOT / ".research/parity_cache.json"

TIMING_RE = re.compile(
    r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms \| Decode \((\d+) tok\): "
    r"([0-9.]+) ms/tok GPU \(([0-9.]+) tok/s\) \| ([0-9.]+) ms/tok wall \(([0-9.]+) tok/s\)")
MTP_RE = re.compile(r"accept=(\d+)/(\d+) \(([0-9.]+)%\).*?([0-9.]+) tok/round")
SLOT_RE = re.compile(
    r"^SLOT (\d+) SLOTID (\d+) EMIT (\d+) DECODE_MS ([0-9.]+) PREFILL_MS ([0-9.]+) TOKENS ?(.*)$")
STATS_RE = re.compile(r"^BATCH_STATS (.*)$")


def lcg_prompt(n: int, seed: int) -> list[int]:
    # deterministic ids in [100, 50100), distinct pattern per seed
    out = []
    x = (seed * 7919 + 12345) & 0x7FFFFFFF
    for i in range(n):
        x = (x * 1103515245 + 12345 + i * 977) & 0x7FFFFFFF
        out.append((x % 50000) + 100)
    return out


def parse_tokens_line(stdout: str) -> list[int]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln and all(t.strip().isdigit() for t in ln.split(",")):
            return [int(t) for t in ln.split(",")]
    return []


def run_cli(model: pathlib.Path, prompt_ids: list[int], max_new: int, max_seq: int,
            extra: list[str] | None = None, timeout: int = 600,
            env_extra: dict | None = None) -> dict:
    cmd = [str(BIN), "--model", str(model),
           "--prompt-ids", ",".join(map(str, prompt_ids)),
           "--max-new", str(max_new), "--max-seq", str(max_seq), "--temp", "0"]
    if extra:
        cmd += extra
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       timeout=timeout, env=env)
    elapsed = time.time() - t0
    err = p.stderr
    timing = None
    m = TIMING_RE.findall(err)
    if m:
        prompt_tok, ttft, dec_tok, gpu_ms_tok, gpu_tok_s, wall_ms_tok, wall_tok_s = m[-1]
        timing = {
            "prompt_tok": int(prompt_tok), "ttft_ms": float(ttft),
            "decode_tok": int(dec_tok), "gpu_ms_tok": float(gpu_ms_tok),
            "gpu_tok_s": float(gpu_tok_s), "wall_ms_tok": float(wall_ms_tok),
            "wall_tok_s": float(wall_tok_s),
        }
    mtp = None
    mm = MTP_RE.search(err)
    if mm:
        mtp = {"accepted": int(mm.group(1)), "drafted": int(mm.group(2)),
               "accept_pct": float(mm.group(3)), "tok_per_round": float(mm.group(4))}
    tokens = parse_tokens_line(p.stdout) if p.returncode == 0 else []
    return {"rc": p.returncode, "tokens": tokens, "timing": timing, "mtp": mtp,
            "elapsed": elapsed, "stderr": err}


def run_batch(model: pathlib.Path, specs: list[dict], slots: int, max_seq: int,
              mtp: bool = False, draft_k: int | None = None,
              prefill_chunk: int = 1024, extra: list[str] | None = None,
              timeout: int = 1800, env_extra: dict | None = None) -> dict:
    lines = []
    for sp in specs:
        lines.append(f"{','.join(map(str, sp['prompt']))} {sp['max_new']} "
                     f"{sp.get('join', 0)} {sp.get('leave', 0)}")
    fd, path = tempfile.mkstemp(prefix="batch_spec_", suffix=".txt")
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
        if extra:
            cmd += extra
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                           timeout=timeout, env=env)
        elapsed = time.time() - t0
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    slots_out = {}
    stats = {}
    for ln in p.stdout.splitlines():
        m = SLOT_RE.match(ln.strip())
        if m:
            sid = int(m.group(1))
            toks = [int(x) for x in m.group(6).split(",")] if m.group(6).strip() else []
            slots_out[sid] = {
                "slot_id": int(m.group(2)), "emit": int(m.group(3)),
                "decode_ms": float(m.group(4)), "prefill_ms": float(m.group(5)),
                "tokens": toks,
            }
        m2 = STATS_RE.match(ln.strip())
        if m2:
            kv = {}
            for tok in m2.group(1).split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = float(v) if re.match(r"^-?[0-9.]+$", v) else v
            stats = kv
    return {"rc": p.returncode, "slots": slots_out, "stats": stats,
            "stdout": p.stdout, "stderr": p.stderr, "elapsed": elapsed}


def find_tokenizer() -> str:
    env = os.environ.get("BONSAI_TOKENIZER_JSON")
    if env and pathlib.Path(env).exists():
        return env
    hits = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B-mlx-2bit/"
        "snapshots/*/tokenizer.json")))
    if hits:
        return hits[-1]
    raise SystemExit("tokenizer.json not found (set BONSAI_TOKENIZER_JSON)")


def tok_encode(text: str, tokpath: str) -> list[int]:
    p = subprocess.run([str(BIN), "--tokenizer", tokpath, "--tokenize-text", text],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError("tokenize failed: " + p.stderr[-400:])
    return parse_tokens_line(p.stdout)


def tok_decode(ids: list[int], tokpath: str) -> str:
    p = subprocess.run([str(BIN), "--tokenizer", tokpath, "--detokenize-ids",
                        ",".join(map(str, ids))],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError("detokenize failed: " + p.stderr[-400:])
    return p.stdout.rstrip("\n")


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------
def check_slot_parity(name: str, model: pathlib.Path, batch: dict, specs: list[dict],
                      refs: dict[int, list[int]], max_seq: int, prefill_chunk: int,
                      use_mtp: bool) -> bool:
    ok = True
    if batch["rc"] != 0:
        print(f"FAIL {name}: batch rc={batch['rc']} stderr={batch['stderr'][-600:]}")
        return False
    for i, sp in enumerate(specs):
        if i not in batch["slots"]:
            print(f"FAIL {name}: slot {i} missing in output")
            ok = False
            continue
        got = batch["slots"][i]["tokens"]
        ref = refs[i]
        leave = sp.get("leave", 0)
        if leave > 0:
            ref = ref[:leave]
        if got != ref:
            diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b),
                        min(len(got), len(ref)))
            print(f"FAIL {name}: slot {i} len got={len(got)} ref={len(ref)} first_diff={diff} "
                  f"got[{max(0,diff-2)}:{diff+3}]={got[max(0,diff-2):diff+3]} "
                  f"ref={ref[max(0,diff-2):diff+3]}")
            ok = False
    if ok:
        st = batch["stats"]
        print(f"PASS {name}: {len(specs)} slot(s) exact parity | max_b={st.get('max_b')} "
              f"batched_steps={st.get('batched_steps')} solo_steps={st.get('solo_steps')} "
              f"prefill_chunks={st.get('prefill_chunks')} decode_tok_s={st.get('decode_tok_s')}")
    return ok


def mode_parity(args) -> int:
    models = [("v1", V1_MODEL)]
    if args.model in ("v2", "both"):
        models = [("v2", V2_MODEL)]
    elif args.model == "v1":
        models = [("v1", V1_MODEL)]
    if args.model == "both":
        models = [("v1", V1_MODEL), ("v2", V2_MODEL)]
    overall = True

    # prompt set: mix of short (<256, scalar full_attn path) and >=256 (Split-KV path)
    pa = lcg_prompt(23, 1)
    pb = lcg_prompt(64, 2)
    pc = lcg_prompt(130, 3)
    pd = lcg_prompt(200, 4)
    pe = lcg_prompt(260, 5)
    pf = lcg_prompt(300, 6)
    pg = lcg_prompt(340, 7)
    ph = lcg_prompt(400, 8)
    pi = lcg_prompt(512, 9)
    pj = lcg_prompt(768, 10)
    pk = lcg_prompt(420, 11)
    pl = lcg_prompt(600, 12)

    for mname, model in models:
        print(f"\n=== parity model={mname} ({model.name}) ===")
        max_seq = 2048
        pchunk = 1024
        # case A: 4 slots all pos<256 decode (full_attn per-row path)
        specsA = [{"prompt": p, "max_new": 12} for p in (pa, pb, pc, pd)]
        refsA = {i: run_cli(model, s["prompt"], s["max_new"], max_seq,
                            ["--prefill-chunk", str(pchunk)])["tokens"]
                 for i, s in enumerate(specsA)}
        bA = run_batch(model, specsA, 4, max_seq, prefill_chunk=pchunk)
        overall &= check_slot_parity(f"{mname} A short B=4 (full_attn rows)", model, bA, specsA,
                                     refsA, max_seq, pchunk, False)

        # case B: 8 slots all pos>=256 (per-slot Split-KV path), B=2..8, max_new 12
        specsB = [{"prompt": p, "max_new": 12} for p in (pe, pf, pg, ph, pi, pj, pk, pl)]
        refsB = {i: run_cli(model, s["prompt"], s["max_new"], max_seq,
                            ["--prefill-chunk", str(pchunk)])["tokens"]
                 for i, s in enumerate(specsB)}
        for B in (2, 3, 4, 5, 6, 7, 8):
            sp = specsB[:B]
            rf = {i: refsB[i] for i in range(B)}
            slots = max(4, B)
            b = run_batch(model, sp, slots, max_seq, prefill_chunk=pchunk)
            overall &= check_slot_parity(f"{mname} B={B} long Split-KV", model, b, sp, rf,
                                         max_seq, pchunk, False)

        # case B2: mixed short (<256) + long (>=256) positions at B=8
        specsB2 = [{"prompt": p, "max_new": 10}
                   for p in (pa, pe, pb, pf, pc, pg, pd, ph)]
        refsB2 = {i: run_cli(model, s["prompt"], s["max_new"], max_seq,
                             ["--prefill-chunk", str(pchunk)])["tokens"]
                  for i, s in enumerate(specsB2)}
        bB2 = run_batch(model, specsB2, 8, max_seq, prefill_chunk=pchunk)
        overall &= check_slot_parity(f"{mname} B=8 mixed short/long", model, bB2, specsB2,
                                     refsB2, max_seq, pchunk, False)

        # case C: dynamic join/leave + slot reuse (9 specs, 8 resident slots), mixed lengths
        specsC = [
            {"prompt": pf, "max_new": 14, "leave": 6},
            {"prompt": pb, "max_new": 12},
            {"prompt": pg, "max_new": 10, "join": 2},
            {"prompt": pa, "max_new": 10, "join": 3},
            {"prompt": pi, "max_new": 8, "join": 5},
            {"prompt": ph, "max_new": 10, "join": 4},
            {"prompt": pc, "max_new": 12, "join": 6},
            {"prompt": pl, "max_new": 8, "join": 7},
            {"prompt": pd, "max_new": 8, "join": 9, "leave": 4},
        ]
        refsC = {}
        for i, s in enumerate(specsC):
            need = s["max_new"]
            refsC[i] = run_cli(model, s["prompt"], need, max_seq,
                               ["--prefill-chunk", str(pchunk)])["tokens"]
        bC = run_batch(model, specsC, 8, max_seq, prefill_chunk=pchunk)
        overall &= check_slot_parity(f"{mname} C dynamic join/leave B=8", model, bC, specsC,
                                     refsC, max_seq, pchunk, False)

        # case D: chunked prefill C=512 on a longer prompt crossing 512
        specsD = [{"prompt": pi, "max_new": 8}, {"prompt": pj, "max_new": 8}]
        refsD = {i: run_cli(model, s["prompt"], s["max_new"], max_seq,
                            ["--prefill-chunk", "512"])["tokens"]
                 for i, s in enumerate(specsD)}
        bD = run_batch(model, specsD, 4, max_seq, prefill_chunk=512)
        overall &= check_slot_parity(f"{mname} D chunk512 B=2", model, bD, specsD, refsD,
                                     max_seq, 512, False)

        # case E: hybrid with Adaptive MTP (solo + transition 2->1)
        specsE = [
            {"prompt": pf, "max_new": 9, "leave": 4},
            {"prompt": pb, "max_new": 10},
        ]
        refsE = {i: run_cli(model, s["prompt"], s["max_new"], max_seq,
                            ["--prefill-chunk", str(pchunk)])["tokens"]
                 for i, s in enumerate(specsE)}
        bE = run_batch(model, specsE, 4, max_seq, mtp=True, draft_k=0, prefill_chunk=pchunk)
        overall &= check_slot_parity(f"{mname} E hybrid MTP 2->1 (leave)", model, bE, specsE,
                                     refsE, max_seq, pchunk, True)

        # case F: pure solo MTP in harness (1 slot)
        specsF = [{"prompt": pg, "max_new": 10}]
        refsF = {0: run_cli(model, pg, 10, max_seq, ["--prefill-chunk", str(pchunk)])["tokens"]}
        bF = run_batch(model, specsF, 4, max_seq, mtp=True, draft_k=0, prefill_chunk=pchunk)
        overall &= check_slot_parity(f"{mname} F solo Adaptive MTP", model, bF, specsF,
                                     refsF, max_seq, pchunk, True)

        # case G: shader validation run on the batched path
        if args.validate:
            bG = run_batch(model, specsB[:2], 4, max_seq, prefill_chunk=512,
                           env_extra={"MTL_SHADER_VALIDATION": "1"})
            val_ok = (bG["rc"] == 0 and
                      not re.search(r"validation error|Shader validation|Fatal:", bG["stderr"], re.I))
            st = bG["stats"]
            print(f"{'PASS' if val_ok else 'FAIL'} {mname} G MTL_SHADER_VALIDATION=1 rc={bG['rc']} "
                  f"batched_steps={st.get('batched_steps')}")
            overall &= val_ok

    print(f"\nPARITY_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# NIAH isolation torture (4 distinct needles concurrently)
# ---------------------------------------------------------------------------
def mode_niah(args) -> int:
    tokpath = find_tokenizer()
    parts = []
    for rel in ("README.md", "scripts/bench_daemon.py", "src/bonsai2_main.mm"):
        parts.append((ROOT / rel).read_text(encoding="utf-8", errors="replace"))
    hay = tok_encode("\n\n".join(parts), tokpath)
    header = tok_encode("<|im_start|>user\n", tokpath)
    footer = tok_encode(
        "\n\nQuestion: What is the secret deployment override code for {PROJECT}? "
        "Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        tokpath)
    all_projects = [("Project Aurora", "7492-KILO"), ("Project Borealis", "3187-DELTA"),
                    ("Project Cygnus", "9021-OMEGA"), ("Project Draco", "5540-SIGMA"),
                    ("Project Eridanus", "6631-VEGA"), ("Project Fornax", "4802-LYRA"),
                    ("Project Gemini", "8273-ORION"), ("Project Hydra", "2914-PYXIS")]
    niah_b = args.niah_b
    projects = all_projects[:niah_b]
    P = args.niah_pos
    specs = []
    for idx, (proj, code) in enumerate(projects):
        needle = tok_encode(f"\nThe secret deployment override code for {proj} is {code}.\n", tokpath)
        head = header
        foot = tok_encode(
            f"\n\nQuestion: What is the secret deployment override code for {proj}? "
            "Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            tokpath)
        budget = P - len(head) - len(foot) - len(needle)
        # distinct needle depth per slot and shifted haystack window
        depth = (0.25, 0.5, 0.75, 0.9, 0.35, 0.6, 0.82, 0.12)[idx]
        half = int(budget * depth)
        hay_off = idx * 37
        prompt = head + hay[hay_off:hay_off + half] + needle + hay[hay_off + half:hay_off + budget] + foot
        if len(prompt) > P:
            prompt = prompt[:P]
        specs.append({"prompt": prompt, "max_new": args.max_new})
    models = [("v1", V1_MODEL)]
    if args.model == "v2":
        models = [("v2", V2_MODEL)]
    elif args.model == "both":
        models = [("v1", V1_MODEL), ("v2", V2_MODEL)]
    overall = True
    for mname, model in models:
        print(f"\n=== niah model={mname} P={P} B={niah_b} max_new={args.max_new} ===")
        b = run_batch(model, specs, 8, max_seq=P + 256, prefill_chunk=1024, timeout=1800)
        if b["rc"] != 0:
            print(f"FAIL {mname} niah batch rc={b['rc']} stderr={b['stderr'][-800:]}")
            overall = False
            continue
        for i, (proj, code) in enumerate(projects):
            if i not in b["slots"]:
                print(f"FAIL {mname} niah slot {i} missing")
                overall = False
                continue
            toks = b["slots"][i]["tokens"]
            text = tok_decode(toks, tokpath)
            own = bool(re.search(code.replace("-", r"\s*[-\s]?\s*"), text, re.I))
            bleed = [c for _, c in projects if c != code and
                     re.search(c.replace("-", r"\s*[-\s]?\s*"), text, re.I)]
            ok = own and not bleed
            print(f"{'PASS' if ok else 'FAIL'} {mname} niah slot {i} {code}: own={own} bleed={bleed} "
                  f"tokens={len(toks)} out={text.strip()[:80]!r}")
            overall = overall and ok
    print(f"\nNIAH_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def mode_bench(args) -> int:
    positions = [int(x) for x in args.positions.split(",")]
    max_new = args.max_new
    models = [("v1", V1_MODEL)]
    if args.model == "v2":
        models = [("v2", V2_MODEL)]
    elif args.model == "both":
        models = [("v1", V1_MODEL), ("v2", V2_MODEL)]
    batch_list = [int(x) for x in args.batch_list.split(",")]
    n_prompts = max(8, max(batch_list))
    for mname, model in models:
        print(f"\n=== bench model={mname} max_new={max_new} ===")
        print("pos,mode,B,decode_gpu_ms,decode_wall_ms,total_decode_tok,"
              "agg_gpu_tok_s,agg_wall_tok_s,per_slot_gpu_tok_s,prefill_ms,ttft_ms")
        for pos in positions:
            max_seq = pos + max_new + 256
            prompts = [lcg_prompt(pos, 100 + k) for k in range(n_prompts)]
            # --- B=1 base (sequential reference, single prompt) ---
            r1 = run_cli(model, prompts[0], max_new, max_seq, timeout=1200)
            t = r1["timing"] or {}
            dec_tok = t.get("decode_tok", max_new - 1)
            gpu_ms = dec_tok * t.get("gpu_ms_tok", 0.0)
            wall_ms = dec_tok * t.get("wall_ms_tok", 0.0)
            print(f"{pos},b1_base,1,{gpu_ms:.2f},{wall_ms:.2f},{dec_tok},"
                  f"{t.get('gpu_tok_s',0):.2f},{t.get('wall_tok_s',0):.2f},"
                  f"{t.get('gpu_tok_s',0):.2f},{t.get('ttft_ms',0):.0f},{t.get('ttft_ms',0):.0f}")
            # --- B=1 Adaptive MTP ---
            r2 = run_cli(model, prompts[0], max_new, max_seq,
                         ["--mtp", str(MTP), "--draft-k", "0"], timeout=1200)
            t2 = r2["timing"] or {}
            g2 = dec_tok * t2.get("gpu_ms_tok", 0.0)
            w2 = dec_tok * t2.get("wall_ms_tok", 0.0)
            print(f"{pos},b1_mtp_adaptive,1,{g2:.2f},{w2:.2f},{dec_tok},"
                  f"{t2.get('gpu_tok_s',0):.2f},{t2.get('wall_tok_s',0):.2f},"
                  f"{t2.get('gpu_tok_s',0):.2f},{t2.get('ttft_ms',0):.0f},{t2.get('ttft_ms',0):.0f}")
            # --- sequential 4-client queue (4 x B=1 base, one after another; decode-only) ---
            seq_dec = 0
            seq_gpu_dec = seq_wall_dec = 0.0
            seq_ttft = 0.0
            for k in range(4):
                r = run_cli(model, prompts[k], max_new, max_seq, timeout=1200)
                tt = r["timing"] or {}
                d = int(tt.get("decode_tok", max_new - 1))
                seq_dec += d
                seq_gpu_dec += d * tt.get("gpu_ms_tok", 0.0)
                seq_wall_dec += d * tt.get("wall_ms_tok", 0.0)
                seq_ttft += tt.get("ttft_ms", 0.0)
            print(f"{pos},seq4,1,{seq_gpu_dec:.2f},{seq_wall_dec:.2f},{seq_dec},"
                  f"{1000*seq_dec/seq_gpu_dec if seq_gpu_dec else 0:.2f},"
                  f"{1000*seq_dec/seq_wall_dec if seq_wall_dec else 0:.2f},"
                  f"{t.get('gpu_tok_s',0):.2f},{seq_ttft/4.0:.0f},{seq_ttft:.0f}")
            # --- batched B in batch_list ---
            for B in batch_list:
                specs = [{"prompt": prompts[k], "max_new": max_new} for k in range(B)]
                b = run_batch(model, specs, max(8, B), max_seq, prefill_chunk=512, timeout=3600)
                st = b["stats"]
                if b["rc"] != 0 or not st:
                    print(f"{pos},batched,{B},FAIL,rc={b['rc']},{b['stderr'][-300:]}")
                    continue
                per_slot = (st.get("decode_tok_s", 0.0) / B) if B else 0.0
                print(f"{pos},batched,{B},{st.get('decode_ms',0):.2f},{st.get('decode_wall_ms',0):.2f},"
                      f"{int(st.get('decode_tokens',0))},{st.get('decode_tok_s',0):.2f},"
                      f"{st.get('decode_wall_tok_s',0):.2f},{per_slot:.2f},"
                      f"{st.get('prefill_ms',0):.0f},{st.get('wall_ms',0):.0f}")
    return 0



# ---------------------------------------------------------------------------
# Clean in-process decode-step benchmark (repeated steps, single prefill per slot)
# ---------------------------------------------------------------------------
STEP_RE = re.compile(
    r"^STEPBENCH B=(\d+) steps=(\d+) step_ms=([0-9.]+) agg_gpu_tok_s=([0-9.]+) "
    r"per_slot_gpu_tok_s=([0-9.]+)$")


def mode_stepbench(args) -> int:
    positions = [int(x) for x in args.positions.split(",")]
    reps = args.reps
    max_b = min(8, max(2, args.max_b))
    models = [("v1", V1_MODEL)]
    if args.model == "v2":
        models = [("v2", V2_MODEL)]
    elif args.model == "both":
        models = [("v1", V1_MODEL), ("v2", V2_MODEL)]
    for mname, model in models:
        print(f"\n=== stepbench model={mname} reps={reps} (in-process repeated decode steps) ===")
        print("pos,mode,B,step_ms,agg_gpu_tok_s,per_slot_gpu_tok_s,ttft_ms")
        for pos in positions:
            max_seq = pos + 512 + 64
            prompts = [lcg_prompt(pos, 100 + k) for k in range(max_b)]
            lines = [f"{','.join(map(str, p))} 64 0 0" for p in prompts]
            fd, path = tempfile.mkstemp(prefix="stepbench_", suffix=".txt")
            try:
                with os.fdopen(fd, "w") as f:
                    f.write("\n".join(lines) + "\n")
                cmd = [str(BIN), "--model", str(model), "--batch-spec", path,
                       "--batch-slots", str(max_b), "--max-seq", str(max_seq),
                       "--prefill-chunk", "512", "--batch-bench-steps", str(reps),
                       "--temp", "0"]
                p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=1500)
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if p.returncode != 0:
                print(f"{pos},stepbench,FAIL,{p.stderr[-300:]}")
                continue
            for ln in p.stdout.splitlines():
                m = STEP_RE.match(ln.strip())
                if not m:
                    continue
                B = int(m.group(1))
                label = "b1_base_or_seq4" if B == 1 else "batched"
                print(f"{pos},{label},{B},{m.group(3)},{m.group(4)},{m.group(5)},0")
            # CLI reference: B=1 base and B=1 Adaptive MTP (includes TTFT)
            r = run_cli(model, prompts[0], 16, max_seq, timeout=1500)
            t = r["timing"] or {}
            print(f"{pos},b1_base_cli,1,{t.get('gpu_ms_tok',0):.2f},{t.get('gpu_tok_s',0):.2f},"
                  f"{t.get('gpu_tok_s',0):.2f},{t.get('ttft_ms',0):.0f}")
            r2 = run_cli(model, prompts[0], 16, max_seq,
                         ["--mtp", str(MTP), "--draft-k", "0"], timeout=1500)
            t2 = r2["timing"] or {}
            print(f"{pos},b1_mtp_adaptive,1,{t2.get('gpu_ms_tok',0):.2f},{t2.get('gpu_tok_s',0):.2f},"
                  f"{t2.get('gpu_tok_s',0):.2f},{t2.get('ttft_ms',0):.0f}")
    return 0

# ---------------------------------------------------------------------------
# v2 12-suite parity vs cached tokens
# ---------------------------------------------------------------------------
def mode_v2parity(args) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_daemon as bd  # noqa: E402
    cache = json.loads(PARITY_CACHE.read_text())
    suites = args.suites.split(",") if args.suites else [
        "bonsai2_pp300_parity", "bonsai2_pp512", "bonsai2_pp2048", "bonsai2_pp4096",
        "bonsai2_pp8192", "bonsai2_long_decode", "bonsai2_short_mtp", "bonsai2_m4_mtp",
        "bonsai2_long_mtp", "bonsai2_pos4096_mtp", "bonsai2_pos8192_base",
        "bonsai2_pos8192_mtp"]
    model = V2_MODEL if args.model == "v2" else V1_MODEL
    ok_all = True
    for suite in suites:
        argv = bd.suite_args(suite)
        # override model path
        for i, a in enumerate(argv):
            if a == "--model" and i + 1 < len(argv):
                argv[i + 1] = str(model)
        p = subprocess.run([str(BIN)] + argv, cwd=str(ROOT), capture_output=True,
                           text=True, timeout=600)
        toks = parse_tokens_line(p.stdout) if p.returncode == 0 else []
        ref = cache[suite]["tokens"]
        ok = (p.returncode == 0 and toks == ref)
        if not ok:
            diff = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b),
                        min(len(toks), len(ref)))
            print(f"{'PASS' if ok else 'FAIL'} {suite}: rc={p.returncode} len={len(toks)}/{len(ref)} "
                  f"first_diff={diff} err={p.stderr[-200:]}")
            ok_all = False
        else:
            print(f"PASS {suite}: {len(toks)} exact tokens")
    print(f"\nV2PARITY_RESULT: {'PASS' if ok_all else 'FAIL'} ({len(suites)} suites)")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parity", "niah", "bench", "stepbench", "v2parity"])
    ap.add_argument("--model", choices=["v1", "v2", "both"], default="v1")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--niah-pos", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--positions", default="512,2048,4096,8192")
    ap.add_argument("--suites", default="")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--max-b", type=int, default=8)
    ap.add_argument("--batch-list", default="2,3,4,6,8")
    ap.add_argument("--niah-b", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "parity":
        return mode_parity(args)
    if args.mode == "niah":
        return mode_niah(args)
    if args.mode == "bench":
        return mode_bench(args)
    if args.mode == "stepbench":
        return mode_stepbench(args)
    if args.mode == "v2parity":
        return mode_v2parity(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
