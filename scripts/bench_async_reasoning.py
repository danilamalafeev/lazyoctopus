#!/usr/bin/env python3
"""25-problem MATH-500 benchmark harness: Standard Sync CoT vs Metal AsyncReasoning.

Stdlib-only (zero pip dependencies; optional sympy used if present).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "scripts" / "data" / "math500_25.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "bench_async_reasoning.json"
HF_MATH500_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=HuggingFaceH4/MATH-500&config=default&split=test&offset=0&length={limit}"
)

FALLBACK_PROBLEMS: list[dict[str, Any]] = [
    {
        "idx": 0,
        "problem": "Convert the point $(0,3)$ in rectangular coordinates to polar coordinates. Enter your answer in the form $(r,\\theta),$ where $r > 0$ and $0 \\le \\theta < 2\\pi.$",
        "answer": r"\left( 3, \frac{\pi}{2} \right)",
        "subject": "Precalculus",
        "level": 2,
        "unique_id": "fallback/0",
    },
    {
        "idx": 1,
        "problem": "Compute $\\frac{1}{2} + \\frac{1}{3} + \\frac{1}{6}$.",
        "answer": "1",
        "subject": "Algebra",
        "level": 1,
        "unique_id": "fallback/1",
    },
    {
        "idx": 2,
        "problem": "If $2x + 5 = 17$, what is the value of $x$?",
        "answer": "6",
        "subject": "Algebra",
        "level": 1,
        "unique_id": "fallback/2",
    },
]


def wrap_math500_prompt(instruction: str) -> str:
    return "Please reason step by step, and put your final answer within \\boxed{}.\n\n" + instruction


def discover_model(profile: str, override: Optional[str]) -> str:
    if override:
        return override
    candidates = (
        ["models/bonsai-2.5-27b-v2.bq35", "models/bonsai-2.5-27b.bq35"]
        if profile == "27b"
        else ["models/bonsai-2-4b.bq35"]
    )
    for rel in candidates:
        p = REPO_ROOT / rel
        if p.exists():
            return str(p)
    return str(REPO_ROOT / candidates[0])


def discover_tokenizer(profile: str, override: Optional[str]) -> str:
    if override:
        return override
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    patterns = (
        [
            f"{hub}/models--prism-ml--Ternary-Bonsai-2.5-27B*/snapshots/*/tokenizer.json",
            f"{hub}/models--prism-ml--Ternary-Bonsai-*/snapshots/*/tokenizer.json",
        ]
        if profile == "27b"
        else [
            f"{hub}/models--prism-ml--Ternary-Bonsai-2-4B*/snapshots/*/tokenizer.json",
            f"{hub}/models--prism-ml--Ternary-Bonsai-*/snapshots/*/tokenizer.json",
        ]
    )
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[-1]
    return ""


def load_dataset(dataset_json: Path, limit: int) -> list[dict[str, Any]]:
    if dataset_json.exists():
        rows = json.loads(dataset_json.read_text(encoding="utf-8"))
        if isinstance(rows, list) and rows:
            return rows[:limit]
    try:
        req = urllib.request.Request(
            HF_MATH500_URL.format(limit=max(1, limit)),
            headers={"User-Agent": "ternary-metal-bench/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = []
        for i, item in enumerate(payload.get("rows", [])[:limit]):
            r = item["row"]
            rows.append(
                {
                    "idx": i,
                    "problem": r["problem"],
                    "answer": r["answer"],
                    "subject": r.get("subject", ""),
                    "level": r.get("level", 0),
                    "unique_id": r.get("unique_id", f"math500_{i}"),
                }
            )
        if rows:
            dataset_json.parent.mkdir(parents=True, exist_ok=True)
            dataset_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
            return rows
    except Exception as exc:
        print(f"[warn] HF MATH-500 fetch failed ({exc}); using compact fallback.", file=sys.stderr)
    return FALLBACK_PROBLEMS[:limit]


def find_last_valid_expression(text: str, prefix: str = "\\boxed{") -> Optional[str]:
    """Exact upstream brace-balanced extractor for the last \\boxed{...} expression."""
    if not text:
        return None
    pos = text.rfind(prefix)
    while pos != -1:
        start = pos + len(prefix)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
        pos = text.rfind(prefix, 0, pos)
    return None


def _normalize_latex(expr: str) -> str:
    s = expr.strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[,!;:\s]", "", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("^\\circ", "").replace("\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("−", "-")
    s = re.sub(r"\\frac\s*\{?([0-9a-zA-Z])\}?\s*\{?([0-9a-zA-Z])\}?", r"\\frac{\1}{\2}", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = s.rstrip(".").strip()
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_python_expr(norm: str) -> str:
    s = norm
    for _ in range(8):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + s[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\{([^{}]+)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"sqrt({m.group(1)})" + s[m.end() :]
    s = s.replace("\\pi", "pi").replace("^", "**")
    s = re.sub(r"(\d)(pi|sqrt|\()", r"\1*\2", s)
    s = re.sub(r"(\)|pi)(\d|\()", r"\1*\2", s)
    return s


def _try_eval_numeric(norm: str) -> Optional[float]:
    if not norm:
        return None
    py = _latex_to_python_expr(norm)
    try:
        return float(Fraction(py))
    except Exception:
        pass
    if re.fullmatch(r"[0-9eE.+\-*/()pisqrt]+", py):
        try:
            val = eval(py, {"__builtins__": {}}, {"pi": math.pi, "sqrt": math.sqrt})
            if isinstance(val, (int, float)) and math.isfinite(val):
                return float(val)
        except Exception:
            pass
    return None


def _split_top_level(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _sympy_equal(a: str, b: str) -> bool:
    try:
        import sympy as sp  # type: ignore

        ea = sp.sympify(_latex_to_python_expr(a))
        eb = sp.sympify(_latex_to_python_expr(b))
        return bool(sp.simplify(ea - eb) == 0)
    except Exception:
        return False


def answers_equivalent(pred: Optional[str], gold: str, tol: float = 1e-5) -> bool:
    if pred is None:
        return False
    na, nb = _normalize_latex(pred), _normalize_latex(gold)
    if na == nb or na.lower() == nb.lower():
        return True
    if "=" in na and "=" not in nb:
        na = na.split("=")[-1]
    elif "=" in nb and "=" not in na:
        nb = nb.split("=")[-1]
    if na == nb:
        return True
    for lch, rch in (("(", ")"), ("[", "]")):
        if na.startswith(lch) and na.endswith(rch) and nb.startswith(lch) and nb.endswith(rch):
            pa = _split_top_level(na[1:-1])
            pb = _split_top_level(nb[1:-1])
            if len(pa) == len(pb) and len(pa) > 1:
                return all(answers_equivalent(x, y, tol) for x, y in zip(pa, pb))
    if "," in na and "," in nb:
        pa, pb = _split_top_level(na), _split_top_level(nb)
        if len(pa) == len(pb) and len(pa) > 1:
            return all(answers_equivalent(x, y, tol) for x, y in zip(pa, pb))
    va, vb = _try_eval_numeric(na), _try_eval_numeric(nb)
    if va is not None and vb is not None:
        return math.isclose(va, vb, rel_tol=tol, abs_tol=tol)
    return _sympy_equal(na, nb)


@dataclasses.dataclass
class RunMetrics:
    idx: int
    unique_id: str
    mode: str
    gold_answer: str
    extracted_answer: Optional[str]
    correct: bool
    ttfa_ms: float
    ttft_thinker_ms: float
    total_wall_ms: float
    thinker_tokens: int
    writer_tokens: int
    total_tokens: int
    tok_s: float
    writer_tok_s: float
    peak_rss_mb: float
    kv_rss_mb: float
    kv_overhead_mb: float
    kv_bytes_copied: int
    mode_checks: int = 0
    mode_yes: int = 0
    mode_no: int = 0
    eos: bool = False
    error: Optional[str] = None


def _parse_json_line(line: str) -> Optional[dict[str, Any]]:
    s = line.strip()
    if not s:
        return None
    if s.startswith("data:"):
        s = s[5:].strip()
        if not s or s == "[DONE]":
            return None
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _child_maxrss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0


def run_cli_problem(
    row: dict[str, Any],
    args: argparse.Namespace,
    async_mode: bool,
) -> RunMetrics:
    wrapped = wrap_math500_prompt(row["problem"])
    cmd = [
        args.binary,
        "--model", args.model,
        "--tokenizer", args.tokenizer,
        "--prompt", wrapped,
        "--max-new", str(args.budget),
        "--max-seq", str(args.max_seq),
        "--ar-events",
    ]
    if async_mode:
        cmd.extend(["--async-reasoning", "--ar-check-interval", str(args.check_interval)])

    t0 = time.monotonic()
    thinker_text: list[str] = []
    writer_text: list[str] = []
    raw_lines: list[str] = []
    thinker_toks = 0
    writer_toks = 0
    ttfa_ms: Optional[float] = None
    ttft_thinker_ms: Optional[float] = None
    kv_rss_mb = 0.0
    kv_overhead_mb = 0.0
    peak_rss_mb = 0.0
    kv_bytes_copied = 0
    mode_checks = 0
    mode_yes = 0
    mode_no = 0
    eos = False
    done_ev: Optional[dict[str, Any]] = None
    in_think = True
    seen_think_open = False
    acc_sync = ""

    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            now_ms = (time.monotonic() - t0) * 1000.0
            ev = _parse_json_line(line)
            if ev is None:
                raw_lines.append(line)
                continue
            et = ev.get("type", "")
            if ev.get("kv_rss_mb") is not None:
                kv_rss_mb = float(ev["kv_rss_mb"])
            if ev.get("kv_bytes_copied") is not None:
                kv_bytes_copied = max(kv_bytes_copied, int(ev["kv_bytes_copied"]))
            if et == "token":
                stream = ev.get("stream", "writer")
                piece = str(ev.get("text", ""))
                el = float(ev.get("elapsed_ms", now_ms))
                if ev.get("ttfa_ms") is not None and float(ev["ttfa_ms"]) >= 0:
                    ttfa_ms = float(ev["ttfa_ms"])
                if stream == "thinker":
                    thinker_text.append(piece)
                    thinker_toks += 1
                    if ttft_thinker_ms is None:
                        ttft_thinker_ms = el
                else:
                    if not async_mode:
                        acc_sync += piece
                        if "<think>" in acc_sync:
                            seen_think_open = True
                        if seen_think_open and in_think and "</think>" in acc_sync:
                            in_think = False
                            after = acc_sync.split("</think>", 1)[1]
                            if after.strip() and ttfa_ms is None:
                                ttfa_ms = el
                        elif not seen_think_open and piece.strip() and ttfa_ms is None:
                            ttfa_ms = el
                        elif not in_think and piece.strip() and ttfa_ms is None:
                            ttfa_ms = el
                    else:
                        if ttfa_ms is None:
                            ttfa_ms = el
                    writer_text.append(piece)
                    writer_toks += 1
            elif et == "mode_switch":
                mode_checks += 1
                mode_yes += 1 if ev.get("continue_writing") else 0
                mode_no += 0 if ev.get("continue_writing") else 1
            elif et == "done":
                done_ev = ev
        _, wait_st, ru = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(wait_st)
        proc.returncode = rc
        child_peak_mb = ru.ru_maxrss / (1024.0 * 1024.0) if sys.platform == "darwin" else ru.ru_maxrss / 1024.0
        if child_peak_mb > 0.0:
            peak_rss_mb = child_peak_mb
        err_msg = None if rc == 0 else (proc.stderr.read() if proc.stderr else f"exit {rc}").strip()[-300:]
    except Exception as exc:
        err_msg = str(exc)

    wall_ms = (time.monotonic() - t0) * 1000.0
    if done_ev:
        # Sync CoT emits "wall_ms"; AsyncReasoning emits "total_wall_ms".
        wall_ms = float(done_ev.get("total_wall_ms", done_ev.get("wall_ms", wall_ms)))
        if done_ev.get("ttfa_ms") is not None and float(done_ev["ttfa_ms"]) >= 0:
            ttfa_ms = float(done_ev["ttfa_ms"])
        if done_ev.get("ttft_thinker_ms") is not None:
            ttft_thinker_ms = float(done_ev["ttft_thinker_ms"])
        thinker_toks = int(done_ev.get("thinker_tokens", thinker_toks))
        writer_toks = int(done_ev.get("writer_tokens", writer_toks))
        kv_rss_mb = float(done_ev.get("kv_rss_mb", kv_rss_mb))
        kv_overhead_mb = float(done_ev.get("kv_overhead_mb", kv_overhead_mb))
        peak_rss_mb = float(done_ev.get("peak_rss_mb", peak_rss_mb))
        kv_bytes_copied = int(done_ev.get("kv_bytes_copied", kv_bytes_copied))
        mode_checks = int(done_ev.get("mode_checks", mode_checks))
        mode_yes = int(done_ev.get("mode_yes", mode_yes))
        mode_no = int(done_ev.get("mode_no", mode_no))
        eos = bool(done_ev.get("eos", eos))
        if done_ev.get("writer_text"):
            writer_text = [str(done_ev["writer_text"])]
        if done_ev.get("thinker_text"):
            thinker_text = [str(done_ev["thinker_text"])]

    if peak_rss_mb <= 0.0:
        peak_rss_mb = _child_maxrss_mb()
    answer_text = "".join(writer_text) or "".join(raw_lines)
    if not async_mode and "</think>" in answer_text:
        answer_text = answer_text.split("</think>", 1)[1]
    # Strict fairness: score ONLY the user-facing Writer/final response (do not mask missing Writer \boxed{} with Thinker).
    extracted = find_last_valid_expression(answer_text)
    total_toks = thinker_toks + writer_toks
    sec = max(wall_ms / 1000.0, 1e-3)
    tok_s = float(done_ev.get("tok_s", total_toks / sec)) if done_ev else total_toks / sec
    writer_tok_s = float(done_ev.get("writer_tok_s", writer_toks / sec)) if done_ev else writer_toks / sec

    return RunMetrics(
        idx=int(row["idx"]),
        unique_id=str(row["unique_id"]),
        mode="async" if async_mode else "sync",
        gold_answer=str(row["answer"]),
        extracted_answer=extracted,
        correct=answers_equivalent(extracted, str(row["answer"])),
        ttfa_ms=ttfa_ms if ttfa_ms is not None else wall_ms,
        ttft_thinker_ms=ttft_thinker_ms if ttft_thinker_ms is not None else 0.0,
        total_wall_ms=wall_ms,
        thinker_tokens=thinker_toks,
        writer_tokens=writer_toks,
        total_tokens=total_toks,
        tok_s=tok_s,
        writer_tok_s=writer_tok_s,
        peak_rss_mb=peak_rss_mb,
        kv_rss_mb=kv_rss_mb,
        kv_overhead_mb=kv_overhead_mb,
        kv_bytes_copied=kv_bytes_copied,
        mode_checks=mode_checks,
        mode_yes=mode_yes,
        mode_no=mode_no,
        eos=eos,
        error=err_msg,
    )


def run_server_sync_problem(row: dict[str, Any], args: argparse.Namespace) -> RunMetrics:
    url = args.server_url.rstrip("/") + "/v1/chat/completions"
    wrapped = wrap_math500_prompt(row["problem"])
    payload = {
        "messages": [{"role": "user", "content": wrapped}],
        "max_tokens": args.budget,
        "temperature": 0.0,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.monotonic()
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    thinker_toks = 0
    writer_toks = 0
    ttfa_ms: Optional[float] = None
    ttft_thinker_ms: Optional[float] = None
    kv_rss_mb = 0.0
    peak_rss_mb = 0.0
    in_think = False
    acc = ""
    err_msg: Optional[str] = None
    eos = False

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                now_ms = (time.monotonic() - t0) * 1000.0
                ev = _parse_json_line(raw.decode("utf-8", errors="replace"))
                if ev is None:
                    continue
                if ev.get("kv_rss_mb") is not None:
                    kv_rss_mb = float(ev["kv_rss_mb"])
                if ev.get("peak_rss_mb") is not None:
                    peak_rss_mb = float(ev["peak_rss_mb"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if choices[0].get("finish_reason") == "stop":
                        eos = True
                    r_piece = delta.get("reasoning_content")
                    c_piece = delta.get("content")
                    if r_piece:
                        reasoning_parts.append(r_piece)
                        thinker_toks += 1
                        if ttft_thinker_ms is None:
                            ttft_thinker_ms = now_ms
                    if c_piece:
                        acc += c_piece
                        if "<think>" in c_piece:
                            in_think = True
                        if in_think:
                            thinker_toks += 1
                            if ttft_thinker_ms is None:
                                ttft_thinker_ms = now_ms
                            if "</think>" in acc:
                                in_think = False
                                after = acc.split("</think>", 1)[1]
                                if after.strip() and ttfa_ms is None:
                                    ttfa_ms = now_ms
                        else:
                            writer_toks += 1
                            if c_piece.strip() and ttfa_ms is None:
                                ttfa_ms = now_ms
                        content_parts.append(c_piece)
    except Exception as exc:
        err_msg = str(exc)

    wall_ms = (time.monotonic() - t0) * 1000.0
    full_content = "".join(content_parts)
    answer_text = full_content.split("</think>", 1)[1] if "</think>" in full_content else full_content
    extracted = find_last_valid_expression(answer_text) or find_last_valid_expression("".join(reasoning_parts))
    total_toks = thinker_toks + writer_toks
    sec = max(wall_ms / 1000.0, 1e-3)
    return RunMetrics(
        idx=int(row["idx"]),
        unique_id=str(row["unique_id"]),
        mode="sync",
        gold_answer=str(row["answer"]),
        extracted_answer=extracted,
        correct=answers_equivalent(extracted, str(row["answer"])),
        ttfa_ms=ttfa_ms if ttfa_ms is not None else wall_ms,
        ttft_thinker_ms=ttft_thinker_ms if ttft_thinker_ms is not None else 0.0,
        total_wall_ms=wall_ms,
        thinker_tokens=thinker_toks,
        writer_tokens=writer_toks,
        total_tokens=total_toks,
        tok_s=total_toks / sec,
        writer_tok_s=writer_toks / sec,
        peak_rss_mb=peak_rss_mb,
        kv_rss_mb=kv_rss_mb,
        kv_overhead_mb=0.0,
        kv_bytes_copied=0,
        eos=eos,
        error=err_msg,
    )


def run_server_async_problem(row: dict[str, Any], args: argparse.Namespace) -> RunMetrics:
    url = args.server_url.rstrip("/") + "/v1/async_reasoning/completions"
    wrapped = wrap_math500_prompt(row["problem"])
    payload = {
        "prompt": wrapped,
        "max_tokens": args.budget,
        "max_new": args.budget,
        "check_interval": args.check_interval,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.monotonic()
    thinker_parts: list[str] = []
    writer_parts: list[str] = []
    thinker_toks = 0
    writer_toks = 0
    ttfa_ms: Optional[float] = None
    ttft_thinker_ms: Optional[float] = None
    kv_rss_mb = 0.0
    kv_overhead_mb = 0.0
    peak_rss_mb = 0.0
    kv_bytes_copied = 0
    mode_checks = 0
    mode_yes = 0
    mode_no = 0
    eos = False
    done_ev: Optional[dict[str, Any]] = None
    err_msg: Optional[str] = None

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                now_ms = (time.monotonic() - t0) * 1000.0
                ev = _parse_json_line(raw.decode("utf-8", errors="replace"))
                if ev is None:
                    continue
                et = ev.get("type", "")
                if ev.get("kv_rss_mb") is not None:
                    kv_rss_mb = float(ev["kv_rss_mb"])
                if ev.get("kv_bytes_copied") is not None:
                    kv_bytes_copied = max(kv_bytes_copied, int(ev["kv_bytes_copied"]))
                if et == "token":
                    stream = ev.get("stream", "")
                    piece = str(ev.get("text", ""))
                    el = float(ev.get("elapsed_ms", now_ms))
                    if ev.get("ttfa_ms") is not None and float(ev["ttfa_ms"]) >= 0:
                        ttfa_ms = float(ev["ttfa_ms"])
                    if stream == "thinker":
                        thinker_parts.append(piece)
                        thinker_toks += 1
                        if ttft_thinker_ms is None:
                            ttft_thinker_ms = el
                    elif stream == "writer":
                        writer_parts.append(piece)
                        writer_toks += 1
                        if ttfa_ms is None:
                            ttfa_ms = el
                elif et == "mode_switch":
                    mode_checks += 1
                    mode_yes += 1 if ev.get("continue_writing") else 0
                    mode_no += 0 if ev.get("continue_writing") else 1
                elif et == "done":
                    done_ev = ev
    except Exception as exc:
        err_msg = str(exc)

    wall_ms = (time.monotonic() - t0) * 1000.0
    if done_ev:
        # Sync CoT emits "wall_ms"; AsyncReasoning emits "total_wall_ms".
        wall_ms = float(done_ev.get("total_wall_ms", done_ev.get("wall_ms", wall_ms)))
        if done_ev.get("ttfa_ms") is not None and float(done_ev["ttfa_ms"]) >= 0:
            ttfa_ms = float(done_ev["ttfa_ms"])
        if done_ev.get("ttft_thinker_ms") is not None:
            ttft_thinker_ms = float(done_ev["ttft_thinker_ms"])
        thinker_toks = int(done_ev.get("thinker_tokens", thinker_toks))
        writer_toks = int(done_ev.get("writer_tokens", writer_toks))
        kv_rss_mb = float(done_ev.get("kv_rss_mb", kv_rss_mb))
        kv_overhead_mb = float(done_ev.get("kv_overhead_mb", kv_overhead_mb))
        peak_rss_mb = float(done_ev.get("peak_rss_mb", peak_rss_mb))
        kv_bytes_copied = int(done_ev.get("kv_bytes_copied", kv_bytes_copied))
        mode_checks = int(done_ev.get("mode_checks", mode_checks))
        mode_yes = int(done_ev.get("mode_yes", mode_yes))
        mode_no = int(done_ev.get("mode_no", mode_no))
        eos = bool(done_ev.get("eos", eos))
        if done_ev.get("writer_text"):
            writer_parts = [str(done_ev["writer_text"])]
        if done_ev.get("thinker_text"):
            thinker_parts = [str(done_ev["thinker_text"])]

    writer_str = "".join(writer_parts)
    extracted = find_last_valid_expression(writer_str)
    total_toks = thinker_toks + writer_toks
    sec = max(wall_ms / 1000.0, 1e-3)
    tok_s = float(done_ev.get("tok_s", total_toks / sec)) if done_ev else total_toks / sec
    writer_tok_s = float(done_ev.get("writer_tok_s", writer_toks / sec)) if done_ev else writer_toks / sec
    return RunMetrics(
        idx=int(row["idx"]),
        unique_id=str(row["unique_id"]),
        mode="async",
        gold_answer=str(row["answer"]),
        extracted_answer=extracted,
        correct=answers_equivalent(extracted, str(row["answer"])),
        ttfa_ms=ttfa_ms if ttfa_ms is not None else wall_ms,
        ttft_thinker_ms=ttft_thinker_ms if ttft_thinker_ms is not None else 0.0,
        total_wall_ms=wall_ms,
        thinker_tokens=thinker_toks,
        writer_tokens=writer_toks,
        total_tokens=total_toks,
        tok_s=tok_s,
        writer_tok_s=writer_tok_s,
        peak_rss_mb=peak_rss_mb,
        kv_rss_mb=kv_rss_mb,
        kv_overhead_mb=kv_overhead_mb,
        kv_bytes_copied=kv_bytes_copied,
        mode_checks=mode_checks,
        mode_yes=mode_yes,
        mode_no=mode_no,
        eos=eos,
        error=err_msg,
    )


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[int(k)]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(runs: list[RunMetrics]) -> dict[str, Any]:
    n = len(runs)
    if n == 0:
        return {}
    ttfas = [r.ttfa_ms for r in runs]
    ttfts = [r.ttft_thinker_ms for r in runs]
    walls_s = [r.total_wall_ms / 1000.0 for r in runs]
    tok_s_list = [r.tok_s for r in runs]
    writer_tok_s_list = [r.writer_tok_s for r in runs]
    correct_n = sum(1 for r in runs if r.correct)
    eos_n = sum(1 for r in runs if r.eos)
    boxed_n = sum(1 for r in runs if r.extracted_answer is not None)
    return {
        "n": n,
        "errors": sum(1 for r in runs if r.error),
        "eos_count": eos_n,
        "boxed_count": boxed_n,
        "ttfa_p50_ms": percentile(ttfas, 50),
        "ttfa_p90_ms": percentile(ttfas, 90),
        "ttfa_mean_ms": statistics.fmean(ttfas),
        "ttft_p50_ms": percentile(ttfts, 50),
        "wall_p50_s": percentile(walls_s, 50),
        "wall_mean_s": statistics.fmean(walls_s),
        "avg_thinker_tokens": statistics.fmean([float(r.thinker_tokens) for r in runs]),
        "avg_writer_tokens": statistics.fmean([float(r.writer_tokens) for r in runs]),
        "avg_total_tokens": statistics.fmean([float(r.total_tokens) for r in runs]),
        "throughput_tok_s_mean": statistics.fmean(tok_s_list),
        "writer_tok_s_mean": statistics.fmean(writer_tok_s_list),
        "accuracy_pct": 100.0 * correct_n / n,
        "accuracy_on_boxed_pct": (100.0 * correct_n / boxed_n) if boxed_n > 0 else 0.0,
        "correct_count": correct_n,
        "peak_rss_mb_max": max(r.peak_rss_mb for r in runs),
        "kv_rss_mb_max": max(r.kv_rss_mb for r in runs),
        "kv_overhead_mb_max": max(r.kv_overhead_mb for r in runs),
        "kv_bytes_copied_total": sum(r.kv_bytes_copied for r in runs),
    }


def format_markdown_table(sync_s: dict[str, Any], async_s: dict[str, Any]) -> str:
    sp50 = sync_s.get("ttfa_p50_ms", 0.0)
    ap50 = async_s.get("ttfa_p50_ms", 0.0)
    sp90 = sync_s.get("ttfa_p90_ms", 0.0)
    ap90 = async_s.get("ttfa_p90_ms", 0.0)
    speedup_p50 = (sp50 / ap50) if ap50 > 0 else 0.0
    speedup_p90 = (sp90 / ap90) if ap90 > 0 else 0.0
    rows = [
        ("TTFA p50 (ms)", f"{sp50:.1f}", f"{ap50:.1f}", f"{speedup_p50:.2f}x"),
        ("TTFA p90 (ms)", f"{sp90:.1f}", f"{ap90:.1f}", f"{speedup_p90:.2f}x"),
        ("TTFA Speedup (p50 / p90)", "1.00x", f"{speedup_p50:.2f}x / {speedup_p90:.2f}x", "—"),
        ("TTFT p50 (ms)", f"{sync_s.get('ttft_p50_ms', 0):.1f}", f"{async_s.get('ttft_p50_ms', 0):.1f}", "—"),
        (
            "Avg Tokens (T / W / tot)",
            f"{sync_s.get('avg_thinker_tokens', 0):.1f} / {sync_s.get('avg_writer_tokens', 0):.1f} / {sync_s.get('avg_total_tokens', 0):.1f}",
            f"{async_s.get('avg_thinker_tokens', 0):.1f} / {async_s.get('avg_writer_tokens', 0):.1f} / {async_s.get('avg_total_tokens', 0):.1f}",
            "—",
        ),
        (
            "EOS / Boxed",
            f"{sync_s.get('eos_count', 0)}/{sync_s.get('n', 0)} / {sync_s.get('boxed_count', 0)}/{sync_s.get('n', 0)}",
            f"{async_s.get('eos_count', 0)}/{async_s.get('n', 0)} / {async_s.get('boxed_count', 0)}/{async_s.get('n', 0)}",
            "—",
        ),
        (
            "Total Wall-Clock p50 / mean (s)",
            f"{sync_s.get('wall_p50_s', 0):.2f} / {sync_s.get('wall_mean_s', 0):.2f}",
            f"{async_s.get('wall_p50_s', 0):.2f} / {async_s.get('wall_mean_s', 0):.2f}",
            f"{(sync_s.get('wall_mean_s', 0) / max(async_s.get('wall_mean_s', 1e-6), 1e-6)):.2f}x",
        ),
        (
            "Throughput (tok/s)",
            f"{sync_s.get('throughput_tok_s_mean', 0):.1f}",
            f"{async_s.get('throughput_tok_s_mean', 0):.1f}",
            "—",
        ),
        (
            "Writer tok/s",
            f"{sync_s.get('writer_tok_s_mean', 0):.1f}",
            f"{async_s.get('writer_tok_s_mean', 0):.1f}",
            "—",
        ),
        (
            "Accuracy (%)",
            f"{sync_s.get('accuracy_pct', 0):.1f}% ({sync_s.get('correct_count', 0)}/{sync_s.get('n', 0)})",
            f"{async_s.get('accuracy_pct', 0):.1f}% ({async_s.get('correct_count', 0)}/{async_s.get('n', 0)})",
            f"{async_s.get('accuracy_pct', 0) - sync_s.get('accuracy_pct', 0):+.1f} pp",
        ),
        (
            "Accuracy | Boxed",
            f"{sync_s.get('accuracy_on_boxed_pct', 0):.1f}% ({sync_s.get('correct_count', 0)}/{sync_s.get('boxed_count', 0)})",
            f"{async_s.get('accuracy_on_boxed_pct', 0):.1f}% ({async_s.get('correct_count', 0)}/{async_s.get('boxed_count', 0)})",
            "—",
        ),
        (
            "Peak RSS (MB)",
            f"{sync_s.get('peak_rss_mb_max', 0):.1f}",
            f"{async_s.get('peak_rss_mb_max', 0):.1f}",
            f"{async_s.get('peak_rss_mb_max', 0) - sync_s.get('peak_rss_mb_max', 0):+.1f} MB",
        ),
        (
            "KV RSS / Overhead (MB)",
            f"{sync_s.get('kv_rss_mb_max', 0):.1f} / {sync_s.get('kv_overhead_mb_max', 0):.2f}",
            f"{async_s.get('kv_rss_mb_max', 0):.1f} / {async_s.get('kv_overhead_mb_max', 0):.2f}",
            "—",
        ),
        (
            "KV Bytes Copied",
            f"{sync_s.get('kv_bytes_copied_total', 0)} B",
            f"{async_s.get('kv_bytes_copied_total', 0)} B",
            "0 B zero-copy" if async_s.get("kv_bytes_copied_total", 0) == 0 else "NON-ZERO",
        ),
    ]
    lines = [
        "| Metric | Standard Sync CoT | Metal AsyncReasoning | Delta / Speedup |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric, s_val, a_val, delta in rows:
        lines.append(f"| {metric} | {s_val} | {a_val} | {delta} |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MATH-500 benchmark: Sync CoT vs Metal AsyncReasoning")
    p.add_argument("--profile", choices=("4b", "27b"), default="4b")
    p.add_argument("--model", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--binary", default=str(REPO_ROOT / "build" / "bonsai2_llm"))
    p.add_argument("--limit", type=int, default=25)
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--max-seq", type=int, default=4096)
    p.add_argument("--check-interval", type=int, default=20)
    p.add_argument("--dataset-json", default=str(DEFAULT_DATASET))
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--mode", choices=("cli", "server"), default="cli")
    p.add_argument("--server-url", default="http://127.0.0.1:8080")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.model = discover_model(args.profile, args.model)
    args.tokenizer = discover_tokenizer(args.profile, args.tokenizer)
    problems = load_dataset(Path(args.dataset_json), args.limit)
    print(f"Loaded {len(problems)} MATH-500 problems | profile={args.profile} | mode={args.mode}")

    sync_runs: list[RunMetrics] = []
    async_runs: list[RunMetrics] = []
    for i, row in enumerate(problems):
        print(f"[{i+1}/{len(problems)}] {row['unique_id']} (gold={row['answer']})", flush=True)
        if args.mode == "server":
            s_res = run_server_sync_problem(row, args)
            a_res = run_server_async_problem(row, args)
        else:
            s_res = run_cli_problem(row, args, async_mode=False)
            a_res = run_cli_problem(row, args, async_mode=True)
        sync_runs.append(s_res)
        async_runs.append(a_res)
        print(
            f"   Sync : TTFA={s_res.ttfa_ms:.0f}ms wall={s_res.total_wall_ms/1000:.2f}s "
            f"ok={s_res.correct} pred={s_res.extracted_answer!r}",
            flush=True,
        )
        print(
            f"   Async: TTFA={a_res.ttfa_ms:.0f}ms wall={a_res.total_wall_ms/1000:.2f}s "
            f"ok={a_res.correct} pred={a_res.extracted_answer!r} kv_copied={a_res.kv_bytes_copied}B",
            flush=True,
        )

    sync_sum = summarize(sync_runs)
    async_sum = summarize(async_runs)
    table = format_markdown_table(sync_sum, async_sum)
    print("\n" + table + "\n")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": {
            "profile": args.profile,
            "model": args.model,
            "tokenizer": args.tokenizer,
            "mode": args.mode,
            "server_url": args.server_url if args.mode == "server" else None,
            "limit": len(problems),
            "budget": args.budget,
            "max_seq": args.max_seq,
            "check_interval": args.check_interval,
        },
        "summary": {
            "sync": sync_sum,
            "async": async_sum,
            "ttfa_p50_speedup": (
                sync_sum["ttfa_p50_ms"] / async_sum["ttfa_p50_ms"]
                if async_sum.get("ttfa_p50_ms", 0) > 0
                else 0.0
            ),
            "ttfa_p90_speedup": (
                sync_sum["ttfa_p90_ms"] / async_sum["ttfa_p90_ms"]
                if async_sum.get("ttfa_p90_ms", 0) > 0
                else 0.0
            ),
        },
        "markdown_table": table,
        "runs": {
            "sync": [dataclasses.asdict(r) for r in sync_runs],
            "async": [dataclasses.asdict(r) for r in async_runs],
        },
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
