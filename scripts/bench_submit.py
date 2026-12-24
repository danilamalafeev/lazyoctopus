#!/usr/bin/env python3
"""CLI client for the single-GPU bench_daemon (stdlib only).

Exits 0 on verdict KEEP / PASS_UNIT / PASS_PARITY_ONLY, 1 otherwise.
Prints compact JSON result.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

OK_VERDICTS = {"KEEP", "PASS_UNIT", "PASS_PARITY_ONLY", "PASS_PROBE"}


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 15) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def default_worktree() -> str:
    try:
        p = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    except Exception:
        pass
    return os.getcwd()


def main() -> int:
    ap = argparse.ArgumentParser(description="Submit a benchmark/verification job to bench_daemon")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--agent", default="researcher")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--unit-gates", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--worktree", default="")
    ap.add_argument("--primary-metric", default="",
                    help="optional primary metric override (e.g. wall_tok_s)")
    ap.add_argument("--probe-argv", action="append", default=[],
                    help="probe suite only: repeatable argv element (argv[0] relative to worktree)")
    ap.add_argument("--probe-timeout", type=int, default=1800)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--poll", type=float, default=1.0)
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    payload = {
        "suite": args.suite,
        "note": args.note,
        "agent": args.agent,
        "pairs": args.pairs,
        "unit_gates": args.unit_gates,
        "validate": args.validate,
        "worktree": args.worktree or default_worktree(),
        "primary_metric": args.primary_metric,
        "probe_argv": args.probe_argv,
        "probe_timeout": args.probe_timeout,
    }
    try:
        sub = http_json("POST", base_url + "/submit", payload)
    except Exception as e:
        print(json.dumps({"error": f"submit failed: {type(e).__name__}: {e}"}))
        return 2
    jid = sub["job_id"]
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        try:
            job = http_json("GET", f"{base_url}/job/{jid}")
        except Exception as e:
            print(json.dumps({"error": f"poll failed: {type(e).__name__}: {e}", "job_id": jid}))
            return 2
        if job.get("status") == "done":
            result = job.get("result") or {}
            print(json.dumps(result, separators=(",", ":")))
            return 0 if result.get("verdict") in OK_VERDICTS else 1
        time.sleep(args.poll)
    print(json.dumps({"error": "timeout waiting for job", "job_id": jid}))
    return 2


if __name__ == "__main__":
    sys.exit(main())
