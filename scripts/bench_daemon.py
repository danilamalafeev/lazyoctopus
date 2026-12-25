#!/usr/bin/env python3
"""Single-GPU benchmark & research state manager for Ternary Metal Engine.

Python 3 stdlib only. One FIFO GPU worker thread, ThreadingHTTPServer on
127.0.0.1:8765, atomic .research/ mutations (BOARD.md, experiments/*.md,
DEAD_ENDS.md, bench_leaderboard.jsonl).

Usage:
  python3 scripts/bench_daemon.py --snapshot-base       # copy build -> .bench_base
  python3 scripts/bench_daemon.py [--cooldown 3.0]      # run daemon
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import json
import os
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.2-stage10"
BINARIES = ("bonsai2_llm", "ternary_llm", "ternary_bench", "ternary_block_bench")
MODEL_27B = "models/bonsai-2.5-27b.bq35"
MTP_27B = "models/bonsai-2.5-27b-mtp.bm2"

VAL_ENV = {
    "MTL_DEBUG_LAYER": "1",
    "MTL_DEBUG_LAYER_ERROR_MODE": "assert",
    "MTL_SHADER_VALIDATION": "1",
    "MTL_SHADER_VALIDATION_ABORT_ON_FAULT": "1",
    "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1",
}

TIMING_RE = re.compile(
    r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms \| Decode \((\d+) tok\): "
    r"([0-9.]+) ms/tok GPU \(([0-9.]+) tok/s\) \| ([0-9.]+) ms/tok wall \(([0-9.]+) tok/s\)"
)
TOKEN_LINE_RE = re.compile(r"^\s*(\d+(?:,\d+)*)\s*$", re.M)

SUITES = {
    "unit_gates": {
        "kind": "unit",
        "primary": "verify_checks",
        "secondary": "block_checks",
    },
    "bonsai2_short_mtp": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "bonsai2_m4_mtp": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "bonsai2_pp512": {
        "kind": "bonsai",
        "primary": "prefill_tok_s",
        "secondary": "gpu_tok_s",
    },
    "bonsai2_pp2048": {
        "kind": "bonsai",
        "primary": "prefill_tok_s",
        "secondary": "gpu_tok_s",
    },
    "bonsai2_long_decode": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "bonsai2_pp4096": {
        "kind": "bonsai",
        "primary": "prefill_tok_s",
        "secondary": "gpu_tok_s",
    },
    "bonsai2_pp300_parity": {
        "kind": "bonsai",
        "primary": "prefill_tok_s",
        "secondary": "gpu_tok_s",
    },
    "bonsai2_long_mtp": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "bonsai2_pos4096_mtp": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "bonsai2_pp8192": {
        "kind": "bonsai",
        "primary": "prefill_tok_s",
        "secondary": "gpu_tok_s",
    },
    "bonsai2_pos8192_base": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "bonsai2_pos8192_mtp": {
        "kind": "bonsai",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "ternary_8b_base": {
        "kind": "ternary",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "ternary_8b_specdec_k2": {
        "kind": "ternary",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "ternary_8b_specdec_k3": {
        "kind": "ternary",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    "ternary_8b_specdec_k4": {
        "kind": "ternary",
        "primary": "gpu_tok_s",
        "secondary": "wall_tok_s",
    },
    # Phase-0/dev probe: daemon-serialized arbitrary executable inside a worktree.
    # Payload must include probe_argv (list of strings, argv[0] relative to worktree).
    "probe": {
        "kind": "probe",
        "primary": "elapsed_s",
        "secondary": "elapsed_s",
    },
}

MODEL_8B = "models/ternary-bonsai-8b.loct"
MODEL_17B = "models/ternary-bonsai-1.7b.loct"


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


@functools.lru_cache(maxsize=8)
def prompt_csv(n: int) -> str:
    """Deterministic prompt ids in [100, 50100) (below vocab & EOS 248044)."""
    ids = [str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(n)]
    return ",".join(ids)


def suite_args(suite: str) -> list[str]:
    if suite == "bonsai2_short_mtp":
        return ["--model", MODEL_27B, "--mtp", MTP_27B, "--draft-k", "0",
                "--max-new", "64", "--max-seq", "1024"]
    if suite == "bonsai2_m4_mtp":
        return ["--model", MODEL_27B, "--mtp", MTP_27B, "--draft-k", "3",
                "--max-new", "64", "--max-seq", "1024"]
    if suite == "bonsai2_pp512":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(512),
                "--max-new", "8", "--max-seq", "1024"]
    if suite == "bonsai2_pp2048":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(2048),
                "--max-new", "8", "--max-seq", "4096"]
    if suite == "bonsai2_long_decode":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(1024),
                "--max-new", "32", "--max-seq", "2048"]
    if suite == "bonsai2_pp4096":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(4096),
                "--max-new", "8", "--max-seq", "6144"]
    if suite == "bonsai2_pp300_parity":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(300),
                "--max-new", "8", "--max-seq", "1024"]
    if suite == "bonsai2_long_mtp":
        return ["--model", MODEL_27B, "--mtp", MTP_27B, "--draft-k", "0",
                "--prompt-ids", prompt_csv(2048), "--max-new", "32", "--max-seq", "4096"]
    if suite == "bonsai2_pos4096_mtp":
        return ["--model", MODEL_27B, "--mtp", MTP_27B, "--draft-k", "0",
                "--prompt-ids", prompt_csv(4096), "--max-new", "32", "--max-seq", "6144"]
    if suite == "bonsai2_pp8192":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(8192),
                "--max-new", "8", "--max-seq", "12288"]
    if suite == "bonsai2_pos8192_base":
        return ["--model", MODEL_27B, "--prompt-ids", prompt_csv(8192),
                "--max-new", "32", "--max-seq", "12288"]
    if suite == "bonsai2_pos8192_mtp":
        return ["--model", MODEL_27B, "--mtp", MTP_27B, "--draft-k", "0",
                "--prompt-ids", prompt_csv(8192), "--max-new", "32", "--max-seq", "12288"]
    if suite == "ternary_8b_base":
        return ["--model", MODEL_8B, "--max-new", "64", "--max-seq", "1024"]
    if suite in ("ternary_8b_specdec_k2", "ternary_8b_specdec_k3", "ternary_8b_specdec_k4"):
        k = suite.rsplit("k", 1)[1]
        return ["--model", MODEL_8B, "--draft-model", MODEL_17B, "--spec-k", k,
                "--max-new", "64", "--max-seq", "1024"]
    raise ValueError(f"Unknown suite: {suite}")


def validation_args(suite: str) -> list[str]:
    args = list(suite_args(suite))
    if "--max-new" in args:
        i = args.index("--max-new")
        if i + 1 < len(args):
            args[i + 1] = "2"
    return args


def parse_metrics(stdout: str, stderr: str) -> dict | None:
    matches = TIMING_RE.findall(stderr)
    if not matches:
        return None
    prompt_tok, ttft_ms, decode_tok, gpu_ms_tok, gpu_tok_s, wall_ms_tok, wall_tok_s = matches[-1]
    m = {
        "prompt_tok": float(prompt_tok),
        "ttft_ms": float(ttft_ms),
        "decode_tok": float(decode_tok),
        "gpu_ms_tok": float(gpu_ms_tok),
        "gpu_tok_s": float(gpu_tok_s),
        "wall_ms_tok": float(wall_ms_tok),
        "wall_tok_s": float(wall_tok_s),
    }
    m["prefill_tok_s"] = (float(prompt_tok) * 1000.0 / float(ttft_ms)) if float(ttft_ms) > 0 else 0.0
    return m


def parse_tokens(stdout: str) -> list[int] | None:
    matches = TOKEN_LINE_RE.findall(stdout)
    if not matches:
        return None
    try:
        return [int(x) for x in matches[-1].split(",")]
    except ValueError:
        return None


def tail_snippet(s: str, n: int = 500) -> str:
    s = (s or "").strip()
    return s[-n:]


class BenchDaemon:
    def __init__(self, args):
        self.args = args
        self.repo_root = os.path.abspath(args.repo_root)
        self.base_dir = (args.base_dir if os.path.isabs(args.base_dir)
                         else os.path.join(self.repo_root, args.base_dir))
        self.log_path = (args.log if os.path.isabs(args.log)
                         else os.path.join(self.repo_root, args.log))
        self.pid_file = (args.pid_file if os.path.isabs(args.pid_file)
                         else os.path.join(self.repo_root, args.pid_file))
        self.research_dir = os.path.join(self.repo_root, ".research")
        self.experiments_dir = os.path.join(self.research_dir, "experiments")
        self.parity_path = os.path.join(self.research_dir, "parity_cache.json")
        os.makedirs(self.experiments_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        self.lock = threading.RLock()
        self.jobs: dict[int, dict] = {}
        self.next_job_id = 1
        self.queue: "queue.Queue[int]" = queue.Queue()
        self.running_job: int | None = None
        self.started_at = time.time()
        self.parity_cache = self._load_parity()
        self.worker = threading.Thread(target=self._worker_loop, name="gpu-worker", daemon=True)
        self.worker.start()

    # ---------------- persistence helpers ----------------
    def _load_parity(self) -> dict:
        try:
            with open(self.parity_path, "r") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_parity(self) -> None:
        os.makedirs(os.path.dirname(self.parity_path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".parity_", dir=os.path.dirname(self.parity_path))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self.parity_cache, f, separators=(",", ":"))
            os.replace(tmp, self.parity_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _atomic_write(self, path: str, text: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "w") as f:
                f.write(text)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # ---------------- GPU process helpers ----------------
    def _run(self, cmd: list[str], cwd: str, env_extra: dict | None = None, timeout: int = 420) -> dict:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, timeout=timeout)
            return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
                    "elapsed": time.time() - t0, "timeout": False}
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return {"rc": -9, "stdout": out, "stderr": err,
                    "elapsed": time.time() - t0, "timeout": True}
        except Exception as e:
            return {"rc": -1, "stdout": "", "stderr": f"{type(e).__name__}: {e}",
                    "elapsed": time.time() - t0, "timeout": False}

    def _run_unit_gates(self, worktree: str) -> dict:
        banner = os.path.join(worktree, "build", "ternary_bench")
        bblock = os.path.join(worktree, "build", "ternary_block_bench")
        r1 = self._run([banner, "--verify-only"], worktree, timeout=300)
        out1 = r1["stdout"] + "\n" + r1["stderr"]
        m_a = re.search(r"All (\d+) verification checks PASSED", out1)
        m_b = re.search(r"All (\d+) per-channel verification checks PASSED", out1)
        v_checks = (int(m_a.group(1)) if m_a else 0) + (int(m_b.group(1)) if m_b else 0)
        v_ok = (r1["rc"] == 0 and m_a is not None and m_b is not None
                and "FAIL" not in out1 and not r1["timeout"])
        r2 = self._run([bblock], worktree, timeout=420)
        out2 = r2["stdout"] + "\n" + r2["stderr"]
        b_checks = len(re.findall(r"\[VERIFY .*?\bPASS\s*$", out2, re.M))
        b_ok = (r2["rc"] == 0 and "All block verification checks PASSED" in out2
                and "FAIL" not in out2 and not r2["timeout"])
        return {
            "passed": bool(v_ok and b_ok),
            "verify_checks": v_checks,
            "per_channel_checks": int(m_b.group(1)) if m_b else 0,
            "block_checks": b_checks,
            "total_checks": v_checks + b_checks,
            "verify_rc": r1["rc"],
            "block_rc": r2["rc"],
            "error": "" if (v_ok and b_ok) else tail_snippet(out1 + "\n" + out2, 600),
        }

    def _changed_metal(self, worktree: str) -> bool:
        files: set[str] = set()
        cmds = [
            ["git", "-C", worktree, "diff", "--name-only", "HEAD"],
            ["git", "-C", worktree, "diff", "--name-only", "--cached"],
            ["git", "-C", worktree, "diff", "--name-only", "research/integration...HEAD"],
        ]
        for cmd in cmds:
            try:
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   text=True, timeout=10)
                if p.returncode == 0:
                    files.update(x.strip() for x in p.stdout.splitlines() if x.strip())
            except Exception:
                pass
        return any(f.endswith(".metal") or "/shaders/" in f for f in files)

    def _run_suite(self, suite: str, is_base: bool, worktree: str,
                   env_extra: dict | None = None, timeout: int = 420) -> dict:
        bin_name = "ternary_llm" if SUITES.get(suite, {}).get("kind") == "ternary" else "bonsai2_llm"
        if is_base:
            exe = os.path.join(self.base_dir, bin_name)
            cwd = self.repo_root
        else:
            exe = os.path.join(worktree, "build", bin_name)
            cwd = worktree
        args = validation_args(suite) if env_extra else suite_args(suite)
        r = self._run([exe] + args, cwd, env_extra=env_extra, timeout=timeout)
        r["metrics"] = parse_metrics(r["stdout"], r["stderr"])
        r["tokens"] = parse_tokens(r["stdout"])
        r["exe"] = exe
        return r

    # ---------------- job processing ----------------
    def submit(self, payload: dict) -> dict:
        suite = payload.get("suite")
        if suite not in SUITES:
            raise ValueError(f"Unknown suite '{suite}'. Valid: {sorted(SUITES)}")
        worktree = payload.get("worktree") or self.repo_root
        if not os.path.isabs(worktree):
            worktree = os.path.join(self.repo_root, worktree)
        worktree = os.path.abspath(worktree)
        pairs = payload.get("pairs", 3)
        try:
            pairs = int(pairs)
        except Exception:
            raise ValueError("pairs must be an integer")
        if pairs < 0:
            raise ValueError("pairs must be >= 0")
        with self.lock:
            jid = self.next_job_id
            self.next_job_id += 1
            job = {
                "job_id": jid,
                "status": "pending",
                "suite": suite,
                "worktree": worktree,
                "agent": str(payload.get("agent") or "orchestrator"),
                "note": str(payload.get("note") or ""),
                "pairs": pairs,
                "unit_gates": bool(payload.get("unit_gates", False)),
                "validate": bool(payload.get("validate", False)),
                "primary_metric": str(payload.get("primary_metric") or "").strip(),
                "probe_argv": list(payload.get("probe_argv") or []),
                "probe_timeout": int(payload.get("probe_timeout") or 1800),
                "submitted_at": now_iso(),
                "result": None,
                "error": "",
            }
            self.jobs[jid] = job
        self.queue.put(jid)
        return {"job_id": jid, "status": "pending"}

    def _worker_loop(self) -> None:
        while True:
            jid = self.queue.get()
            try:
                with self.lock:
                    job = self.jobs[jid]
                    job["status"] = "running"
                    job["started_at"] = time.time()
                    self.running_job = jid
                result = self._process_job(job)
                with self.lock:
                    job["result"] = result
                    job["status"] = "done"
                    job["finished_at"] = time.time()
                    self.running_job = None
                    self._append_leaderboard(result)
            except Exception as e:
                with self.lock:
                    job = self.jobs[jid]
                    result = {
                        "job_id": jid, "suite": job.get("suite"), "verdict": "FAIL_ERROR",
                        "error": f"{type(e).__name__}: {e}", "ts": now_iso(),
                    }
                    job["result"] = result
                    job["status"] = "done"
                    job["error"] = result["error"]
                    job["finished_at"] = time.time()
                    self.running_job = None
                    self._append_leaderboard(result)
            finally:
                self.queue.task_done()
                if self.args.cooldown > 0:
                    time.sleep(self.args.cooldown)

    def _append_leaderboard(self, result: dict) -> None:
        compact = {k: v for k, v in result.items()
                   if k not in ("base_metrics", "cand_metrics", "unit_gates_detail", "cand_tail")}
        with self.lock:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(compact, separators=(",", ":")) + "\n")
                f.flush()

    def _process_job(self, job: dict) -> dict:
        t0 = time.time()
        suite = job["suite"]
        wt = job["worktree"]
        pairs = job["pairs"]
        jid = job["job_id"]
        meta = {
            "job_id": jid,
            "suite": suite,
            "worktree": os.path.relpath(wt, self.repo_root) if wt.startswith(self.repo_root) else wt,
            "agent": job["agent"],
            "note": job["note"],
            "pairs": pairs,
            "ts": now_iso(),
        }
        if not os.path.isdir(wt):
            return {**meta, "verdict": "FAIL_ERROR", "error": f"worktree not found: {wt}",
                    "elapsed_s": round(time.time() - t0, 2)}

        if suite == "probe":
            argv = job.get("probe_argv") or []
            if not argv or not all(isinstance(x, str) for x in argv):
                return {**meta, "verdict": "FAIL_ERROR", "error": "probe suite requires nonempty probe_argv list[str]",
                        "elapsed_s": round(time.time() - t0, 2)}
            r = self._run(argv, wt, timeout=int(job.get("probe_timeout") or 1800))
            ok = (r["rc"] == 0 and not r["timeout"])
            return {**meta, "verdict": "PASS_PROBE" if ok else "FAIL_PROBE",
                    "parity": "N/A", "primary_metric": "elapsed_s",
                    "rc": r["rc"], "timeout": r["timeout"],
                    "elapsed_s": round(r["elapsed"], 3),
                    "stdout": r["stdout"], "stderr": r["stderr"]}

        # unit_gates standalone suite
        if suite == "unit_gates":
            ug = self._run_unit_gates(wt)
            verdict = "PASS_UNIT" if ug["passed"] else "FAIL_UNIT"
            return {**meta, "verdict": verdict, "unit_gates": ug,
                    "primary_metric": "verify_checks", "base_median": None, "cand_median": None,
                    "speedup": None, "drift_pct": 0.0, "parity": "N/A",
                    "elapsed_s": round(time.time() - t0, 2)}

        # optional unit gates pre-check
        ug = None
        if job["unit_gates"]:
            ug = self._run_unit_gates(wt)
            if not ug["passed"]:
                return {**meta, "verdict": "FAIL_UNIT", "unit_gates": ug,
                        "primary_metric": SUITES[suite]["primary"], "parity": "N/A",
                        "elapsed_s": round(time.time() - t0, 2)}

        # shader validation pass on any shader change / explicit validate
        need_val = job["validate"] or self._changed_metal(wt)
        if need_val:
            vr = self._run_suite(suite, is_base=False, worktree=wt, env_extra=VAL_ENV, timeout=420)
            bad = (vr["rc"] != 0 or vr["timeout"] or
                   re.search(r"validation error|Shader validation|Fatal:", vr["stderr"], re.I) is not None)
            if bad:
                return {**meta, "verdict": "FAIL_SHADER_VAL",
                        "error": tail_snippet(vr["stderr"] or vr["stdout"], 4000),
                        "primary_metric": SUITES[suite]["primary"], "parity": "N/A",
                        "elapsed_s": round(time.time() - t0, 2)}

        spec = SUITES[suite]
        primary = spec["primary"]
        secondary = spec["secondary"]
        override = str(job.get("primary_metric") or "").strip()
        if override:
            if override == secondary:
                primary, secondary = secondary, primary
            else:
                primary = override
                if secondary == primary:
                    secondary = spec["primary"]

        with self.lock:
            cached = self.parity_cache.get(suite)
        cached_tokens = cached.get("tokens") if isinstance(cached, dict) else None

        pre_base = None
        if cached_tokens is None:
            b = self._run_suite(suite, True, wt, timeout=420)
            if b["rc"] != 0 or b["metrics"] is None or b["tokens"] is None:
                return {**meta, "verdict": "FAIL_ERROR",
                        "error": "baseline run failed: " + tail_snippet(b["stderr"], 500),
                        "primary_metric": primary, "parity": "N/A",
                        "elapsed_s": round(time.time() - t0, 2)}
            cached_tokens = b["tokens"]
            with self.lock:
                self.parity_cache[suite] = {"tokens": cached_tokens, "created": now_iso()}
                self._save_parity()
            pre_base = b

        base_samples: list[dict] = []
        cand_samples: list[dict] = []
        cand_tokens = None
        last_cand_tail = ""

        if pairs == 0:
            c = self._run_suite(suite, False, wt, timeout=420)
            if c["rc"] != 0 or c["metrics"] is None or c["tokens"] is None:
                return {**meta, "verdict": "FAIL_CRASH",
                        "error": tail_snippet(c["stderr"] or c["stdout"], 600),
                        "primary_metric": primary, "parity": "N/A",
                        "elapsed_s": round(time.time() - t0, 2)}
            cand_tokens = c["tokens"]
            if cand_tokens != cached_tokens:
                diff = next((i for i, (a, b_) in enumerate(zip(cand_tokens, cached_tokens)) if a != b_),
                            min(len(cand_tokens), len(cached_tokens)))
                return {**meta, "verdict": "FAIL_PARITY", "parity": "FAIL",
                        "primary_metric": primary, "first_diff_idx": diff,
                        "base_tokens": cached_tokens[:32], "cand_tokens": cand_tokens[:32],
                        "base_len": len(cached_tokens), "cand_len": len(cand_tokens),
                        "elapsed_s": round(time.time() - t0, 2)}
            return {**meta, "verdict": "PASS_PARITY_ONLY", "parity": "PASS",
                    "primary_metric": primary, "base_median": None, "cand_median": None,
                    "speedup": None, "drift_pct": 0.0,
                    "cand_metrics": {k: v for k, v in c["metrics"].items()},
                    "unit_gates": ug, "elapsed_s": round(time.time() - t0, 2)}

        for r in range(pairs):
            if r == 0 and pre_base is not None:
                b = pre_base
            else:
                b = self._run_suite(suite, True, wt, timeout=420)
            if b["rc"] != 0 or b["metrics"] is None:
                return {**meta, "verdict": "FAIL_ERROR",
                        "error": "baseline run failed: " + tail_snippet(b["stderr"], 500),
                        "primary_metric": primary, "parity": "N/A",
                        "elapsed_s": round(time.time() - t0, 2)}
            base_samples.append(b["metrics"])

            c = self._run_suite(suite, False, wt, timeout=420)
            if c["rc"] != 0 or c["metrics"] is None or c["tokens"] is None:
                return {**meta, "verdict": "FAIL_CRASH",
                        "error": tail_snippet(c["stderr"] or c["stdout"], 600),
                        "primary_metric": primary, "parity": "N/A",
                        "elapsed_s": round(time.time() - t0, 2)}
            cand_tokens = c["tokens"]
            if cand_tokens != cached_tokens:
                diff = next((i for i, (x, y) in enumerate(zip(cand_tokens, cached_tokens)) if x != y),
                            min(len(cand_tokens), len(cached_tokens)))
                return {**meta, "verdict": "FAIL_PARITY", "parity": "FAIL",
                        "primary_metric": primary, "first_diff_idx": diff,
                        "base_tokens": cached_tokens[:32], "cand_tokens": cand_tokens[:32],
                        "base_len": len(cached_tokens), "cand_len": len(cand_tokens),
                        "base_samples": base_samples,
                        "elapsed_s": round(time.time() - t0, 2)}
            cand_samples.append(c["metrics"])
            last_cand_tail = tail_snippet(c["stderr"], 700)

        def med(samples: list[dict], key: str) -> float | None:
            vals = [s[key] for s in samples if key in s and s[key] is not None]
            return float(statistics.median(vals)) if vals else None

        base_med = {k: med(base_samples, k) for k in base_samples[0]}
        cand_med = {k: med(cand_samples, k) for k in cand_samples[0]}
        base_primary = base_med.get(primary)
        cand_primary = cand_med.get(primary)
        base_secondary = base_med.get(secondary)
        cand_secondary = cand_med.get(secondary)
        speedup = (cand_primary / base_primary) if (base_primary and cand_primary is not None) else None
        drift_pct = 0.0
        if len(base_samples) >= 2:
            first = base_samples[0].get(primary) or 0.0
            last = base_samples[-1].get(primary) or 0.0
            if first:
                drift_pct = (last - first) / first * 100.0
        verdict = "KEEP" if (speedup is not None and speedup >= 1.02) else "REVERT_NO_GAIN"

        def _rn(d: dict) -> dict:
            return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if v is not None}

        return {
            **meta,
            "verdict": verdict,
            "parity": "PASS",
            "primary_metric": primary,
            "base_median": round(base_primary, 4) if base_primary is not None else None,
            "cand_median": round(cand_primary, 4) if cand_primary is not None else None,
            "speedup": round(speedup, 4) if speedup is not None else None,
            "secondary_metric": secondary,
            "base_secondary_median": round(base_secondary, 4) if base_secondary is not None else None,
            "cand_secondary_median": round(cand_secondary, 4) if cand_secondary is not None else None,
            "drift_pct": round(drift_pct, 3),
            "base_metrics": _rn(base_med),
            "cand_metrics": _rn(cand_med),
            "unit_gates": ug,
            "cand_tail": last_cand_tail,
            "elapsed_s": round(time.time() - t0, 2),
        }

    # ---------------- board / experiments ----------------
    def _board_path(self) -> str:
        return os.path.join(self.research_dir, "BOARD.md")

    def _parse_board(self) -> tuple[list[str], list[list]]:
        path = self._board_path()
        try:
            lines = open(path, "r").read().splitlines()
        except OSError:
            lines = ["# Research Board"] + [f"## {s}" for s in ("BACKLOG", "IN_PROGRESS", "KEPT", "KILLED")]
        preamble: list[str] = []
        sections: list[list] = []
        current = None
        for line in lines:
            if line.startswith("## "):
                current = line[3:].strip()
                sections.append([current, []])
            elif current is None:
                preamble.append(line)
            else:
                sections[-1][1].append(line)
        if not sections:
            sections = [[s, []] for s in ("BACKLOG", "IN_PROGRESS", "KEPT", "KILLED")]
        return preamble, sections

    def _write_board(self, preamble: list[str], sections: list[list]) -> None:
        out = list(preamble)
        for name, body in sections:
            out.append(f"## {name}")
            # trim leading/trailing empty lines; keep one blank after heading
            while body and not body[0].strip():
                body = body[1:]
            while body and not body[-1].strip():
                body = body[:-1]
            if body:
                out.append("")
                out.extend(body)
            out.append("")
        self._atomic_write(self._board_path(), "\n".join(out).rstrip() + "\n")

    def _board_move(self, task: str, target: str, meta_suffix: str) -> dict:
        with self.lock:
            preamble, sections = self._parse_board()
            found = None
            for name, body in sections:
                new_body = []
                for line in body:
                    if line.lstrip().startswith("-") and task in line and found is None:
                        found = line
                    else:
                        new_body.append(line)
                body[:] = new_body
            if found is None:
                found = f"- **{task}** — task"
            found = re.sub(r"\s*_\([^()]*\)_\s*$", "", found).rstrip()
            moved = f"{found} _({meta_suffix})_"
            target_section = next((s for s in sections if s[0] == target), None)
            if target_section is None:
                target_section = [target, []]
                sections.append(target_section)
            target_section[1].append(moved)
            self._write_board(preamble, sections)
            return {"ok": True, "task": task, "section": target}

    def board_claim(self, payload: dict) -> dict:
        task = payload.get("task")
        if not task:
            raise ValueError("task is required")
        agent = payload.get("agent") or "researcher"
        branch = payload.get("branch") or ""
        note = payload.get("note") or ""
        suffix = f"agent={agent}, branch={branch}, claimed={now_iso()}"
        if note:
            suffix += f", note={note}"
        return self._board_move(task, "IN_PROGRESS", suffix)

    def board_finish(self, payload: dict) -> dict:
        task = payload.get("task")
        if not task:
            raise ValueError("task is required")
        verdict = str(payload.get("verdict") or "KILLED")
        agent = payload.get("agent") or "researcher"
        kept = verdict in ("KEEP", "PASS_PARITY_ONLY", "PASS", "PASS_UNIT")
        section = "KEPT" if kept else "KILLED"
        parts = [f"verdict={verdict}", f"agent={agent}", f"finished={now_iso()}"]
        for k in ("commit", "metric_delta", "note"):
            v = payload.get(k)
            if v:
                parts.append(f"{k}={v}")
        res = self._board_move(task, section, ", ".join(parts))
        lesson = (payload.get("lesson") or "").strip()
        if lesson and not kept:
            res["dead_end_appended"] = self._append_dead_end(lesson, tag=task)
        return res

    def _append_dead_end(self, lesson: str, tag: str = "") -> bool:
        path = os.path.join(self.research_dir, "DEAD_ENDS.md")
        with self.lock:
            try:
                lines = open(path, "r").read().splitlines()
            except OSError:
                lines = ["# Dead Ends", "", "## Distilled Lessons"]
            entry = f"- **[{tag}]** {lesson}" if tag else f"- {lesson}"
            if any(lesson in ln for ln in lines):
                return False
            # find Distilled Lessons section
            hidx = next((i for i, l in enumerate(lines) if l.strip().lower() == "## distilled lessons"), None)
            if hidx is None:
                if lines and lines[-1].strip():
                    lines.append("")
                lines.extend(["## Distilled Lessons", ""])
                hidx = len(lines) - 2
            end = next((i for i in range(hidx + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
            insert_at = end
            while insert_at > hidx + 1 and not lines[insert_at - 1].strip():
                insert_at -= 1
            lines.insert(insert_at, entry)
            self._atomic_write(path, "\n".join(lines).rstrip() + "\n")
            return True

    @staticmethod
    def _yaml_val(v) -> str:
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, list):
            return "[" + ", ".join(BenchDaemon._yaml_val(x) for x in v) + "]"
        return json.dumps(str(v), ensure_ascii=False)

    def log_experiment(self, payload: dict) -> dict:
        with self.lock:
            os.makedirs(self.experiments_dir, exist_ok=True)
            nums = []
            for name in os.listdir(self.experiments_dir):
                m = re.match(r"exp_(\d+)_", name)
                if m:
                    nums.append(int(m.group(1)))
            num = (max(nums) + 1) if nums else 1
            exp_id = f"exp_{num:03d}"
            slug_raw = payload.get("slug") or payload.get("title") or payload.get("task") or "experiment"
            slug = re.sub(r"[^a-z0-9]+", "_", str(slug_raw).lower()).strip("_")[:64] or "experiment"
            filename = f"{exp_id}_{slug}.md"
            path = os.path.join(self.experiments_dir, filename)

            tags = payload.get("tags") or []
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            fields = [
                ("id", exp_id),
                ("task", payload.get("task", "")),
                ("agent", payload.get("agent", "")),
                ("branch", payload.get("branch", "")),
                ("suite", payload.get("suite", "")),
                ("target_kernel", payload.get("target_kernel", "")),
                ("bottleneck", payload.get("bottleneck", "")),
                ("verdict", payload.get("verdict", "")),
                ("base_median", payload.get("base_median")),
                ("cand_median", payload.get("cand_median")),
                ("speedup", payload.get("speedup")),
                ("drift_pct", payload.get("drift_pct")),
                ("pairs", payload.get("pairs")),
                ("date", now_iso()),
                ("tags", tags),
            ]
            fm = ["---"]
            for k, v in fields:
                fm.append(f"{k}: {self._yaml_val(v)}")
            fm.append("---")

            title = payload.get("title") or payload.get("task") or exp_id
            body = [f"# {exp_id} — {title}", ""]
            if payload.get("note"):
                body.extend([str(payload["note"]).strip(), ""])
            if payload.get("hypothesis"):
                body.extend([f"**Hypothesis:** {payload['hypothesis']}", ""])
            body.append("| Metric | Base | Candidate | Speedup |")
            body.append("| --- | ---: | ---: | ---: |")
            body.append(f"| {payload.get('suite', '')} ({payload.get('metric', 'primary')}) | "
                        f"{payload.get('base_median', '')} | {payload.get('cand_median', '')} | "
                        f"{payload.get('speedup', '')}× |")
            body.append("")
            if payload.get("files"):
                body.extend([f"**Files:** {payload['files']}", ""])
            if payload.get("commit"):
                body.extend([f"**Commit:** `{payload['commit']}`", ""])
            if payload.get("lesson"):
                body.extend([f"**Lesson:** {payload['lesson']}", ""])
            body.append(f"**Tags:** {', '.join(tags) if tags else '—'}")
            text = "\n".join(fm) + "\n\n" + "\n".join(body) + "\n"
            self._atomic_write(path, text)
            dead = bool(payload.get("dead_end") or payload.get("append_lesson"))
            appended = False
            if dead and payload.get("lesson"):
                appended = self._append_dead_end(str(payload["lesson"]),
                                                 tag=str(payload.get("task") or exp_id))
            return {"ok": True, "id": exp_id,
                    "path": os.path.relpath(path, self.repo_root),
                    "dead_end_appended": appended}

    def reload_base(self) -> dict:
        with self.lock:
            self.parity_cache = {}
            self._save_parity()
        return {"ok": True, "cleared_parity_cache": True}

    def leaderboard(self, n: int = 20) -> dict:
        entries = []
        with self.lock:
            try:
                lines = open(self.log_path, "r").read().splitlines()
            except OSError:
                lines = []
        for line in reversed(lines[-max(0, n):]):
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
        return {"entries": entries, "count": len(entries)}

    def queue_status(self) -> dict:
        with self.lock:
            pending = [{"job_id": j["job_id"], "suite": j["suite"], "agent": j["agent"],
                        "worktree": j["worktree"]}
                       for j in sorted(self.jobs.values(), key=lambda x: x["job_id"])
                       if j["status"] == "pending"]
            running = None
            if self.running_job is not None and self.running_job in self.jobs:
                j = self.jobs[self.running_job]
                running = {"job_id": j["job_id"], "suite": j["suite"], "agent": j["agent"],
                           "worktree": j["worktree"], "started_at": j.get("started_at")}
        busy = running is not None
        return {"running": running, "pending": pending, "queue_len": len(pending),
                "busy": busy, "cooldown": self.args.cooldown}

    def health(self) -> dict:
        qs = self.queue_status()
        return {"status": "ok", "version": VERSION, "pid": os.getpid(),
                "uptime_s": round(time.time() - self.started_at, 1),
                "busy": qs["busy"], "queue_len": qs["queue_len"],
                "base_dir": self.base_dir, "log": self.log_path}


def snapshot_base(repo_root: str, base_dir: str) -> dict:
    src_dir = os.path.join(os.path.abspath(repo_root), "build")
    dst_dir = os.path.abspath(base_dir)
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    for name in BINARIES:
        src = os.path.join(src_dir, name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing build binary: {src}")
        dst = os.path.join(dst_dir, name)
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        copied.append(name)
    manifest = {
        "snapshot_at": now_iso(),
        "source": src_dir,
        "binaries": copied,
        "git_head": subprocess.run(["git", "-C", os.path.abspath(repo_root), "rev-parse", "HEAD"],
                                   stdout=subprocess.PIPE, text=True).stdout.strip(),
    }
    with open(os.path.join(dst_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    parity_path = os.path.join(os.path.abspath(repo_root), ".research", "parity_cache.json")
    if os.path.exists(parity_path):
        os.unlink(parity_path)
    return manifest


def make_handler(daemon: BenchDaemon):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except Exception:
                n = 0
            raw = self.rfile.read(n) if n > 0 else b""
            if not raw:
                return {}
            data = json.loads(raw.decode())
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            try:
                if u.path == "/health":
                    return self._send(200, daemon.health())
                if u.path == "/queue":
                    return self._send(200, daemon.queue_status())
                if u.path == "/leaderboard":
                    qs = urllib.parse.parse_qs(u.query)
                    n = int(qs.get("n", ["20"])[0])
                    return self._send(200, daemon.leaderboard(n))
                if u.path.startswith("/job/"):
                    jid = int(u.path.split("/")[-1])
                    with daemon.lock:
                        job = daemon.jobs.get(jid)
                        if not job:
                            return self._send(404, {"error": "job not found"})
                        public = {k: v for k, v in job.items()}
                        if public.get("status") == "done" and isinstance(public.get("result"), dict):
                            public["result"] = public["result"]
                    return self._send(200, public)
                return self._send(404, {"error": "not found"})
            except Exception as e:
                return self._send(400, {"error": f"{type(e).__name__}: {e}"})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            try:
                body = self._read_json()
                if u.path == "/submit":
                    return self._send(200, daemon.submit(body))
                if u.path == "/reload-base":
                    return self._send(200, daemon.reload_base())
                if u.path == "/board/claim":
                    return self._send(200, daemon.board_claim(body))
                if u.path == "/board/finish":
                    return self._send(200, daemon.board_finish(body))
                if u.path == "/experiment/log":
                    return self._send(200, daemon.log_experiment(body))
                return self._send(404, {"error": "not found"})
            except Exception as e:
                return self._send(400, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Single-GPU benchmark & research state manager")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--base-dir", default=".bench_base")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--cooldown", type=float, default=3.0)
    ap.add_argument("--log", default=".research/bench_leaderboard.jsonl")
    ap.add_argument("--pid-file", default=".research/daemon.pid")
    ap.add_argument("--snapshot-base", action="store_true")
    args = ap.parse_args()

    repo_root = os.path.abspath(args.repo_root)
    base_dir = args.base_dir if os.path.isabs(args.base_dir) else os.path.join(repo_root, args.base_dir)
    if args.snapshot_base:
        manifest = snapshot_base(repo_root, base_dir)
        print(json.dumps(manifest, indent=2))
        return 0

    daemon = BenchDaemon(args)
    pid_path = daemon.pid_file
    os.makedirs(os.path.dirname(pid_path), exist_ok=True)
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()) + "\n")
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(daemon))
    httpd.daemon_threads = True

    def _sig(signum, frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    print(f"[bench_daemon] pid={os.getpid()} http://{args.host}:{args.port} "
          f"root={repo_root} base={daemon.base_dir} cooldown={args.cooldown}", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        try:
            if os.path.exists(pid_path) and open(pid_path).read().strip() == str(os.getpid()):
                os.unlink(pid_path)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
