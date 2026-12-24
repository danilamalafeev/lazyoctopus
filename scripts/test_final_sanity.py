#!/usr/bin/env python3
"""Read-only end-to-end sanity & torture test for build/bonsai2_llm (Bonsai-2.5-27B + MTP).

Covers:
  1. Needle-in-a-Haystack at P=4096 and P=7500 with real tokenizer text
     (default W8A8, --prefill-fp16, Base and Adaptive MTP --draft-k 0).
  2. Non-multiple-of-256 prompt boundaries P=513/1000/2500/4097 with
     default / --prefill-fp16 / --prefill-chunk 512 / --prefill-chunk 0.
  3. 512-token greedy generation stability Base vs Adaptive MTP.
  4. --serve multi-turn prefix reuse (8 turns), RSS stability, mid-stream
     disconnect, over-max-seq request, and flat repeated-request leak check.

Writes no tracked repo files; temporary directories are cleaned up automatically.
Requires built binaries, models, and the local Qwen3.5/Bonsai-2.5 tokenizer.json
(override tokenizer path with BONSAI_TOKENIZER_JSON).
"""
from __future__ import annotations

import glob
import http.client
import json
import os
import pathlib
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

try:
    from tokenizers import Tokenizer
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"This test needs the local tokenizers package/tokenizer.json: {exc}")

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "build/bonsai2_llm"
MODEL = pathlib.Path(os.environ.get("BONSAI_MODEL", str(ROOT / "models/bonsai-2.5-27b.bq35")))
MTP = pathlib.Path(os.environ.get("BONSAI_MTP", str(ROOT / "models/bonsai-2.5-27b-mtp.bm2")))
if not MODEL.is_absolute():
    MODEL = (ROOT / MODEL).resolve()
if not MTP.is_absolute():
    MTP = (ROOT / MTP).resolve()
DEFAULT_SNAP_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B-mlx-2bit/snapshots/*/tokenizer.json"
)
TIMING_RE = re.compile(
    r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms \| Decode \((\d+) tok\): "
    r"([0-9.]+) ms/tok GPU \(([0-9.]+) tok/s\) \| ([0-9.]+) ms/tok wall \(([0-9.]+) tok/s\)"
)
MTP_RE = re.compile(r"accept=(\d+)/(\d+) \(([0-9.]+)%\).*?([0-9.]+) tok/round")
SERVE_RE = re.compile(
    r"\[serve\] req#(\d+) prompt=(\d+) reuse=(\d+) suffix=(\d+) max_tokens=(\d+) "
    r"stream=(\d+) gen=(\d+) ttft=([0-9.]+)ms finish=(\S+) client_disconnected=(\d+)"
)


def find_tokenizer() -> str:
    env = os.environ.get("BONSAI_TOKENIZER_JSON")
    if env and pathlib.Path(env).exists():
        return env
    hits = sorted(glob.glob(DEFAULT_SNAP_GLOB))
    if hits:
        return hits[-1]
    raise SystemExit(
        "Qwen3.5/Bonsai-2.5 tokenizer.json not found in HF cache; set BONSAI_TOKENIZER_JSON=<path>"
    )


def run_cmd(args: list[str], timeout: int = 240) -> dict:
    cmd = ["/usr/bin/time", "-l", str(BIN)] + args
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - t0
    out = p.stdout.strip()
    toks = []
    if out:
        last = out.splitlines()[-1]
        if last and all(x.strip().isdigit() for x in last.split(",")):
            toks = [int(x) for x in last.split(",")]
    err = p.stderr
    timing = None
    for m in TIMING_RE.finditer(err):
        timing = m
    if timing:
        ttft_ms = float(timing.group(2))
        gpu_tok_s = float(timing.group(5))
        wall_tok_s = float(timing.group(7))
        decode_tok = int(timing.group(3))
    else:
        ttft_ms = gpu_tok_s = wall_tok_s = None
        decode_tok = None
    rss_bytes = None
    m = re.search(r"(\d+)\s+maximum resident set size", err)
    if m:
        rss_bytes = int(m.group(1))
    mtp = None
    mm = MTP_RE.search(err)
    if mm:
        mtp = {
            "accepted": int(mm.group(1)),
            "drafted": int(mm.group(2)),
            "accept_pct": float(mm.group(3)),
            "tok_per_round": float(mm.group(4)),
        }
    return {
        "rc": p.returncode,
        "tokens": toks,
        "decode_tok": decode_tok,
        "ttft_ms": ttft_ms,
        "gpu_tok_s": gpu_tok_s,
        "wall_tok_s": wall_tok_s,
        "rss_gb": (rss_bytes / (1024 ** 3)) if rss_bytes else None,
        "timeout": False,
        "elapsed_s": elapsed,
        "stderr": err,
        "mtp": mtp,
        "timing": bool(timing),
    }


def dec(tok: Tokenizer, tokens: list[int]) -> str:
    return tok.decode(tokens, skip_special_tokens=True)


def metrics_text(tok: Tokenizer, tokens: list[int], text: str) -> dict:
    printable = sum(1 for c in text if c.isprintable() or c in "\n\t\r")
    ratio = printable / max(1, len(text))
    longest_run = 0
    run = 0
    prev = None
    for t in tokens:
        if t == prev:
            run += 1
        else:
            prev = t
            run = 1
        longest_run = max(longest_run, run)
    grams = [tuple(tokens[i:i + 12]) for i in range(max(0, len(tokens) - 11))]
    max_ngram = max((grams.count(g) for g in set(grams)), default=0) if grams else 0
    bad_ids = [t for t in tokens if not (0 <= t < 248320)]
    return {
        "text_len": len(text),
        "printable_ratio": round(ratio, 3),
        "has_replacement": "\ufffd" in text,
        "bad_ids": len(bad_ids),
        "longest_same_token_run": longest_run,
        "max_repeated_12gram": max_ngram,
        "distinct_ratio": round(len(set(tokens)) / max(1, len(tokens)), 3),
        "has_nan_word": bool(re.search(r"\b(?:nan|inf)\b", text, re.I)),
        "nonempty": bool(text.strip()),
    }


def coherence_ok(m: dict) -> bool:
    return (
        m["nonempty"]
        and not m["has_replacement"]
        and m["bad_ids"] == 0
        and m["printable_ratio"] >= 0.95
        and m["longest_same_token_run"] < 16
    )


def exact_match(a: list[int], b: list[int]) -> tuple[int, int, int | None]:
    n = min(len(a), len(b))
    matches = 0
    first_div = None
    for i in range(n):
        if a[i] == b[i]:
            matches += 1
        elif first_div is None:
            first_div = i
    if len(a) != len(b) and first_div is None:
        first_div = n
    return matches, n, first_div


def main() -> int:
    snap = find_tokenizer()
    tok = Tokenizer.from_file(snap)
    print(f"TOKENIZER: {snap} (vocab={tok.get_vocab_size()})")
    run_cmd_ok = BIN.exists() and MODEL.exists() and MTP.exists()
    if not run_cmd_ok:
        raise SystemExit(f"Missing binary/model: {BIN} / {MODEL} / {MTP}")
    with open(MODEL, "rb") as mf:
        model_magic = mf.read(8)
    b243_model = (model_magic == b"BQ350002")
    print(f"MODEL: {MODEL} ({model_magic.decode('ascii', 'replace')}) | BONSAI_MODEL/BONSAI_MTP override supported")
    if b243_model:
        print("NOTE: BQ350002 (v2) has no --prefill-fp16 path; FP16 NIAH/boundary checks are skipped (not counted as PASS).")
    print(f"HAYSTACK: {ROOT}")

    parts = []
    for rel in ("README.md", "scripts/bench_daemon.py", "scripts/plot_mlx_stage10.py", "src/bonsai2_main.mm"):
        parts.append((ROOT / rel).read_text(encoding="utf-8", errors="replace"))
    hay_text = "\n\n".join(parts)
    hay_ids = tok.encode(hay_text).ids
    print(f"HAYSTACK: real README+code, {len(hay_ids)} tokens")
    assert len(hay_ids) >= 12000
    assert all(0 <= i < 248320 for i in hay_ids[:10000])

    overall = []  # (section, name, status, detail)

    # ------------------------------------------------------------------
    # 1. NIAH at ~4096 and ~7500 tokens
    # ------------------------------------------------------------------
    needle_text = "\nThe secret deployment override code for Project Aurora is 7492-KILO.\n"
    needle_ids = tok.encode(needle_text).ids
    header_ids = tok.encode("<|im_start|>user\n").ids
    footer_ids = tok.encode(
        "\n\nQuestion: What is the secret deployment override code for Project Aurora? "
        "Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ).ids

    print("\n=== 1. NIAH (real text, needle at ~50% depth) ===")
    for P in (4096, 7500):
        budget = P - len(header_ids) - len(footer_ids) - len(needle_ids)
        half = budget // 2
        prompt_ids = header_ids + hay_ids[:half] + needle_ids + hay_ids[half:budget] + footer_ids
        assert len(prompt_ids) == P
        depth = (len(header_ids) + half) / P
        variants = [
            ("W8A8 Base", []),
            ("W8A8 MTP", ["--mtp", str(MTP), "--draft-k", "0"]),
        ]
        if b243_model:
            print(f"NIAH P={P}: SKIP FP16 Base/FP16 MTP (--prefill-fp16 unsupported for BQ350002)")
        else:
            variants += [
                ("FP16 Base", ["--prefill-fp16"]),
                ("FP16 MTP", ["--prefill-fp16", "--mtp", str(MTP), "--draft-k", "0"]),
            ]
        for name, extra in variants:
            args = [
                "--model", str(MODEL), "--prompt-ids", ",".join(map(str, prompt_ids)),
                "--max-new", "32", "--max-seq", "12288", "--temp", "0",
            ] + extra
            try:
                r = run_cmd(args, timeout=300)
            except subprocess.TimeoutExpired:
                r = {"rc": -9, "tokens": [], "timeout": True, "ttft_ms": None,
                     "gpu_tok_s": None, "wall_tok_s": None, "rss_gb": None, "mtp": None}
            text = dec(tok, r["tokens"]) if r["tokens"] else ""
            found = bool(re.search(r"7492\s*[-\s]?\s*KILO", text, re.I))
            ok = r["rc"] == 0 and not r["timeout"] and found and len(r["tokens"]) > 0
            status = "PASS" if ok else "FAIL"
            print(
                f"NIAH P={P} depth={depth:.3f} {name}: {status} | rc={r['rc']} found={found} "
                f"ttft={r['ttft_ms']}ms gpu={r['gpu_tok_s']} wall={r['wall_tok_s']} "
                f"rss={r['rss_gb']}GB tokens={len(r['tokens'])}"
            )
            print(f"  OUTPUT: {text.strip()[:300]!r}")
            overall.append((
                "NIAH", f"P={P} {name}", status,
                f"found={found}, TTFT={r['ttft_ms']}ms, GPU={r['gpu_tok_s']} tok/s, "
                f"RSS={r['rss_gb']:.2f}GB" if r['rss_gb'] else f"found={found}, TTFT={r['ttft_ms']}ms",
            ))

    # ------------------------------------------------------------------
    # 2. Non-multiple-of-256 prompt boundary test
    # ------------------------------------------------------------------
    print("\n=== 2. Non-multiple-of-256 prompt boundary test ===")
    tail_ids = tok.encode("\n\nInstruction: Summarize the key ideas in the text above in one clear sentence.\n").ids
    helper_head = tok.encode("<|im_start|>user\n").ids
    helper_foot = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").ids
    for P in (513, 1000, 2500, 4097):
        budget = P - len(helper_head) - len(helper_foot) - len(tail_ids)
        prompt_ids = helper_head + hay_ids[:budget] + tail_ids + helper_foot
        assert len(prompt_ids) == P
        variants = [
            ("default", []),
            ("chunk512", ["--prefill-chunk", "512"]),
            ("chunk0", ["--prefill-chunk", "0"]),
        ]
        if not b243_model:
            variants.insert(1, ("fp16", ["--prefill-fp16"]))
        runs = {}
        for name, extra in variants:
            args = [
                "--model", str(MODEL), "--prompt-ids", ",".join(map(str, prompt_ids)),
                "--max-new", "32", "--max-seq", "6144", "--temp", "0",
            ] + extra
            r = run_cmd(args, timeout=180)
            text = dec(tok, r["tokens"]) if r["tokens"] else ""
            m = metrics_text(tok, r["tokens"], text) if r["tokens"] else {}
            coherent = bool(r["tokens"]) and coherence_ok(m)
            runs[name] = {"r": r, "text": text, "m": m, "coherent": coherent}
        d, c5, c0 = runs["default"], runs["chunk512"], runs["chunk0"]
        chunk_exact = d["r"]["tokens"] == c5["r"]["tokens"] == c0["r"]["tokens"]
        no_crash = all(x["r"]["rc"] == 0 and not x["r"]["timeout"] for x in runs.values())
        rss_vals = [x["r"]["rss_gb"] for x in runs.values() if x["r"]["rss_gb"]]
        rss_clean = bool(rss_vals) and max(rss_vals) < 12.0
        ok = no_crash and chunk_exact and rss_clean and all(x["coherent"] for x in runs.values())
        if b243_model:
            m_df, n_df, div_df = 0, 0, None
            print(
                f"BOUNDARY P={P}: {'PASS' if ok else 'FAIL'} | FP16 skipped (BQ350002 unsupported) | "
                f"chunk512-vs-0 exact={chunk_exact} | rss={[round(v,2) for v in rss_vals]}GB"
            )
            print(f"  default snippet: {d['text'].strip()[:160]!r}")
            overall.append((
                "Boundary", f"P={P}", "PASS" if ok else "FAIL",
                f"FP16 skipped (BQ350002), chunk exact={chunk_exact}, "
                f"RSS={[round(v,2) for v in rss_vals]}GB",
            ))
        else:
            f = runs["fp16"]
            m_df, n_df, div_df = exact_match(d["r"]["tokens"], f["r"]["tokens"])
            print(
                f"BOUNDARY P={P}: {'PASS' if ok else 'FAIL'} | W8A8-vs-FP16 greedy={m_df}/{n_df} first_diff={div_df} | "
                f"chunk512-vs-0 exact={chunk_exact} | rss={[round(v,2) for v in rss_vals]}GB"
            )
            print(f"  default snippet: {d['text'].strip()[:160]!r}")
            if d["text"] != f["text"]:
                print(f"  fp16 snippet:    {f['text'].strip()[:160]!r}")
            overall.append((
                "Boundary", f"P={P}", "PASS" if ok else "FAIL",
                f"W8A8-vs-FP16 {m_df}/{n_df}, chunk exact={chunk_exact}, "
                f"RSS={[round(v,2) for v in rss_vals]}GB",
            ))

    # ------------------------------------------------------------------
    # 3. Long generation stability (--max-new 512)
    # ------------------------------------------------------------------
    print("\n=== 3. Long generation stability (512 tokens) ===")
    code_q = (
        "<|im_start|>user\nWrite a clean C++20 lock-free ring buffer and explain memory ordering."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    code_ids = tok.encode(code_q).ids
    long_runs = {}
    for name, extra in [("Base", []), ("Adaptive MTP", ["--mtp", str(MTP), "--draft-k", "0"])]:
        args = [
            "--model", str(MODEL), "--prompt-ids", ",".join(map(str, code_ids)),
            "--max-new", "512", "--max-seq", "2048", "--temp", "0",
        ] + extra
        r = run_cmd(args, timeout=300)
        text = dec(tok, r["tokens"])
        m = metrics_text(tok, r["tokens"], text)
        long_runs[name] = {"r": r, "text": text, "m": m}
        print(
            f"LONG {name}: rc={r['rc']} tokens={len(r['tokens'])} ttft={r['ttft_ms']}ms "
            f"GPU={r['gpu_tok_s']} Wall={r['wall_tok_s']} tok/s rss={r['rss_gb']}GB mtp={r['mtp']}"
        )
        print(f"  metrics: {m}")
        print(f"  FIRST120: {text[:120]!r}")
        print(f"  LAST120:  {text[-120:]!r}")
    b, a = long_runs["Base"], long_runs["Adaptive MTP"]
    matches, n, first_div = exact_match(b["r"]["tokens"], a["r"]["tokens"])
    match_rate = matches / max(1, max(len(b["r"]["tokens"]), len(a["r"]["tokens"])))
    coherent_b, coherent_a = coherence_ok(b["m"]), coherence_ok(a["m"])
    rep_ok_b = b["m"]["max_repeated_12gram"] <= 24 and b["m"]["distinct_ratio"] >= 0.25
    rep_ok_a = a["m"]["max_repeated_12gram"] <= 24 and a["m"]["distinct_ratio"] >= 0.25
    ok = (
        b["r"]["rc"] == 0 and a["r"]["rc"] == 0
        and len(b["r"]["tokens"]) >= 400 and len(a["r"]["tokens"]) >= 400
        and coherent_b and coherent_a and rep_ok_b and rep_ok_a
        and b["r"]["rss_gb"] and a["r"]["rss_gb"]
        and max(b["r"]["rss_gb"], a["r"]["rss_gb"]) < 12.0
        and match_rate >= 0.99
    )
    status = "PASS" if ok else "FAIL"
    print(
        f"LONG pair: {status} | exact greedy match={matches}/{n} rate={match_rate:.4f} "
        f"first_diff={first_div} | coherent Base={coherent_b} MTP={coherent_a} | "
        f"rep_ok Base={rep_ok_b} MTP={rep_ok_a}"
    )
    overall.append((
        "LongGen", "512-token Base vs Adaptive MTP", status,
        f"tokens {len(b['r']['tokens'])}/{len(a['r']['tokens'])}, match={matches}/{n}, "
        f"GPU={b['r']['gpu_tok_s']}/{a['r']['gpu_tok_s']} tok/s, "
        f"RSS={b['r']['rss_gb']:.2f}/{a['r']['rss_gb']:.2f}GB" if b['r']['rss_gb'] else f"match={matches}/{n}",
    ))

    # ------------------------------------------------------------------
    # 4. Multi-turn agentic stress test (--serve)
    # ------------------------------------------------------------------
    print("\n=== 4. Multi-turn agentic stress (--serve, max-seq 8192) ===")
    tmpdir = tempfile.mkdtemp(prefix="bonsai_torture_")
    log_path = pathlib.Path(tmpdir) / "serve.log"
    proc = None
    try:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        logf = open(log_path, "w")
        proc = subprocess.Popen(
            [str(BIN), "--model", str(MODEL), "--serve", str(port), "--max-seq", "8192", "--max-new", "64"],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=logf, text=True,
        )
        healthy = False
        deadline = time.time() + 45
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.3)
        if not healthy:
            raise RuntimeError(f"server failed to start; log={log_path.read_text()[-2000:]}")

        def rss_mb() -> float:
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(proc.pid)],
                                 capture_output=True, text=True).stdout
            return float(out.strip()) / 1024.0 if out.strip() else -1.0

        def read_new_serve_line(expect_req: int | None = None, timeout: float = 30.0) -> str | None:
            t0 = time.time()
            while time.time() - t0 < timeout:
                if log_path.exists():
                    for line in log_path.read_text(errors="replace").splitlines():
                        m = SERVE_RE.search(line)
                        if m and (expect_req is None or int(m.group(1)) == expect_req):
                            return line
                time.sleep(0.05)
            return None

        def post_json(payload: dict, timeout: float = 90.0):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
            body = json.dumps(payload)
            t0 = time.time()
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json", "Connection": "close"})
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", errors="replace")
            headers = {k.lower(): v for k, v in resp.getheaders()}
            conn.close()
            return resp.status, headers, data, time.time() - t0

        shared_ids = hay_ids[:3000]
        turns_q = [
            "Explain what a lock-free ring buffer is in two sentences.",
            "What is the difference between acquire and release memory ordering?",
            "Give one example of a false sharing bug.",
            "How does speculative decoding work?",
            "What is Gated DeltaNet?",
            "Why is chunked prefill useful for long prompts?",
            "What does prefix caching save in an agentic loop?",
            "Summarize the conversation in one sentence.",
        ]
        cum = list(shared_ids)
        rss_samples = [rss_mb()]
        turn_ttfts = []
        turn_prompt_lens = []
        turn_oks = []
        for idx, q in enumerate(turns_q, 1):
            turn_ids = tok.encode(
                f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ).ids
            prompt_ids = cum + turn_ids
            status, headers, data, elapsed = post_json(
                {"prompt_ids": prompt_ids, "max_tokens": 24, "stream": False}, timeout=120
            )
            logline = read_new_serve_line(idx, timeout=20)
            sm = SERVE_RE.search(logline) if logline else None
            if sm:
                prompt_len, reuse_len, suffix_len, ttft = (
                    int(sm.group(2)), int(sm.group(3)), int(sm.group(4)), float(sm.group(8))
                )
            else:
                prompt_len, reuse_len, suffix_len, ttft = len(prompt_ids), None, None, None
            body = {}
            try:
                body = json.loads(data)
            except Exception:
                pass
            out_ids = body.get("token_ids") or []
            out_text = dec(tok, out_ids) if out_ids else ""
            reused_hdr = headers.get("x-prefix-reused")
            reused_body = body.get("prefix_reused")
            rss = rss_mb()
            rss_samples.append(rss)
            turn_ttfts.append(ttft if ttft is not None else 0.0)
            turn_prompt_lens.append(prompt_len)
            turn_ok = (
                status == 200 and logline is not None and bool(out_ids)
                and (idx == 1 or bool(body.get("prefix_reused") or reused_hdr == "1"))
            )
            turn_oks.append(turn_ok)
            print(
                f"SERVE turn{idx}: {'PASS' if turn_ok else 'FAIL'} | prompt={prompt_len} reuse={reuse_len} "
                f"suffix={suffix_len} hdr_reused={reused_hdr} body_reused={reused_body} "
                f"gen={len(out_ids)} ttft={ttft}ms wall={elapsed:.2f}s rss={rss:.1f}MB"
            )
            print(f"  Q: {q[:90]} -> A: {out_text.strip()[:100]!r}")
            if status != 200:
                raise RuntimeError(f"turn {idx} HTTP {status}: {data[:500]}")
            end_ids = tok.encode("<|im_end|>\n").ids
            cum = prompt_ids + out_ids + end_ids

        rss_vals = rss_samples
        warmup_jump = rss_vals[2] - rss_vals[0]
        turn2_to_8 = rss_vals[8] - rss_vals[2]
        delta_tokens = turn_prompt_lens[7] - turn_prompt_lens[1]
        expected_kv_mb = delta_tokens * (64.0 * 1024.0 * 2.0) / (1024.0 * 1024.0)
        kv_match_residual = turn2_to_8 - expected_kv_mb
        later = [t for t in turn_ttfts[1:] if t > 0]
        med_later = statistics.median(later) if later else 0.0
        speedup = (turn_ttfts[0] / med_later) if med_later > 0 else None
        turns_ok = all(turn_oks)
        rss_ok = abs(kv_match_residual) < 20.0
        print(
            f"SERVE 8-turn summary: turns_ok={turns_ok} | TTFT first={turn_ttfts[0]:.1f}ms "
            f"later_median={med_later:.1f}ms speedup={speedup:.2f}x | "
            f"RSS start={rss_vals[0]:.1f}MB after_t2={rss_vals[2]:.1f}MB end={rss_vals[8]:.1f}MB "
            f"warmup_jump={warmup_jump:.1f}MB turn2->8={turn2_to_8:.1f}MB "
            f"expected_KV={expected_kv_mb:.1f}MB residual={kv_match_residual:+.1f}MB"
        )
        overall.append((
            "Serve", "8-turn prefix reuse + RSS", "PASS" if (turns_ok and rss_ok) else "FAIL",
            f"turns={turns_ok}, speedup={speedup:.2f}x, RSS t2->8={turn2_to_8:.1f}MB "
            f"vs K/V expected={expected_kv_mb:.1f}MB",
        ))

        print("\n--- Serve mid-stream disconnect ---")
        disconn_req_id = len(turns_q) + 1
        disconn_prompt = cum + tok.encode(
            "<|im_start|>user\nExplain prefix reuse with a short example.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ).ids
        payload = json.dumps({"prompt_ids": disconn_prompt, "max_tokens": 64, "stream": True}).encode()
        sock = socket.create_connection(("127.0.0.1", port), timeout=15)
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode() + payload
        sock.sendall(req)
        received = b""
        sock.settimeout(15)
        while b"data:" not in received and len(received) < 4096:
            chunk = sock.recv(1024)
            if not chunk:
                break
            received += chunk
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()
        logline = read_new_serve_line(disconn_req_id, timeout=20)
        dm = SERVE_RE.search(logline) if logline else None
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            health_after_disconnect = r.status
        disconn_ok = proc.poll() is None and dm is not None and health_after_disconnect == 200
        print(
            f"DISCONNECT: {'PASS' if disconn_ok else 'FAIL'} | got={len(received)}B "
            f"log={logline.strip() if logline else None} health={health_after_disconnect} rss={rss_mb():.1f}MB"
        )
        overall.append((
            "Serve", "Mid-stream disconnect", "PASS" if disconn_ok else "FAIL",
            f"health={health_after_disconnect}, disconnected={dm.group(10) if dm else None}",
        ))

        print("\n--- Serve request exceeding max-seq (8192) ---")
        over_ids = hay_ids[:8200]
        status, headers, data, elapsed = post_json(
            {"prompt_ids": over_ids, "max_tokens": 8, "stream": False}, timeout=30
        )
        alive = proc.poll() is None
        err_ok = status == 400 and "max_seq" in data and alive
        status2, hdr2, data2, el2 = post_json(
            {"prompt_ids": hay_ids[:32], "max_tokens": 8, "stream": False}, timeout=60
        )
        follow_ok = status2 == 200 and alive and proc.poll() is None
        over_ok = err_ok and follow_ok
        print(
            f"OVERSIZE: {'PASS' if over_ok else 'FAIL'} | status={status} body={data.strip()[:200]!r} "
            f"alive={alive} followup_status={status2} followup_ok={follow_ok} rss={rss_mb():.1f}MB"
        )
        overall.append((
            "Serve", "Over max-seq graceful 400", "PASS" if over_ok else "FAIL",
            f"HTTP {status}, follow-up HTTP {status2}, alive={alive}",
        ))

        flat_rss = [rss_mb()]
        flat_ok = True
        for _ in range(5):
            st, hh, dd, _ = post_json(
                {"prompt_ids": hay_ids[:64], "max_tokens": 4, "stream": False}, timeout=60
            )
            flat_ok = flat_ok and st == 200
            flat_rss.append(rss_mb())
        flat_delta = flat_rss[-1] - flat_rss[0]
        flat_span = max(flat_rss) - min(flat_rss)
        flat_rss_ok = flat_ok and flat_span < 10.0
        print(
            f"FLAT 5x64-token requests: {'PASS' if flat_rss_ok else 'FAIL'} | "
            f"RSS {[round(v,1) for v in flat_rss]} MB span={flat_span:.1f}MB delta={flat_delta:+.1f}MB"
        )
        overall.append((
            "Serve", "No per-request RSS leak (flat)", "PASS" if flat_rss_ok else "FAIL",
            f"5x64-token requests RSS span={flat_span:.1f}MB",
        ))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        shutil.rmtree(tmpdir, ignore_errors=True)

    print("\n=== FINAL PASS/FAIL TABLE ===")
    for section, name, status, detail in overall:
        print(f"{status:4s} | {section:8s} | {name:32s} | {detail}")
    all_ok = all(s == "PASS" for _, _, s, _ in overall)
    print(
        f"\nOVERALL: {'PASS' if all_ok else 'FAIL'} "
        f"({sum(1 for x in overall if x[2] == 'PASS')}/{len(overall)} checks passed)"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
