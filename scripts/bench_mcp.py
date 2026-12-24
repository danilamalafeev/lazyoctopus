#!/usr/bin/env python3
"""Zero-dep stdio JSON-RPC 2.0 MCP server for bench_daemon (http://127.0.0.1:8765).

Tools:
  submit_benchmark, read_leaderboard, bench_queue_status,
  board_claim, board_finish, log_experiment
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request

BASE_URL = "http://127.0.0.1:8765"
PROTOCOL_VERSION = "2024-11-05"
OK_VERDICTS = {"KEEP", "PASS_UNIT", "PASS_PARITY_ONLY"}


def http_json(method: str, path: str, payload: dict | None = None, timeout: float = 30) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


TOOLS = [
    {
        "name": "submit_benchmark",
        "description": "Submit a single-GPU benchmark/verification job and wait for the structured verdict "
                       "(KEEP / REVERT_NO_GAIN / PASS_UNIT / PASS_PARITY_ONLY / FAIL_*).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {"type": "string", "enum": [
                    "unit_gates", "bonsai2_short_mtp", "bonsai2_m4_mtp",
                    "bonsai2_pp512", "bonsai2_pp2048", "bonsai2_long_decode",
                    "bonsai2_pp4096", "bonsai2_pp300_parity", "bonsai2_long_mtp",
                    "bonsai2_pos4096_mtp", "bonsai2_pp8192", "bonsai2_pos8192_base",
                    "bonsai2_pos8192_mtp", "ternary_8b_base", "ternary_8b_specdec_k2",
                    "ternary_8b_specdec_k3", "ternary_8b_specdec_k4"]},
                "note": {"type": "string"},
                "agent": {"type": "string"},
                "pairs": {"type": "integer", "minimum": 0, "default": 3},
                "unit_gates": {"type": "boolean", "default": False},
                "validate": {"type": "boolean", "default": False},
                "worktree": {"type": "string"},
                "timeout_s": {"type": "number", "default": 1800},
            },
            "required": ["suite"],
        },
    },
    {
        "name": "read_leaderboard",
        "description": "Read the most recent benchmark leaderboard entries (newest first).",
        "inputSchema": {
            "type": "object",
            "properties": {"n": {"type": "integer", "minimum": 1, "default": 20}},
        },
    },
    {
        "name": "bench_queue_status",
        "description": "Show daemon health, running job, and pending FIFO queue.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "board_claim",
        "description": "Move a task id to IN_PROGRESS on .research/BOARD.md and tag the agent/branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "agent": {"type": "string"},
                "branch": {"type": "string"},
                "note": {"type": "string"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "board_finish",
        "description": "Move a task id to KEPT/KILLED on .research/BOARD.md; append lesson to DEAD_ENDS.md on killed.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "agent": {"type": "string"},
                "verdict": {"type": "string"},
                "commit": {"type": "string"},
                "metric_delta": {"type": "string"},
                "lesson": {"type": "string"},
                "note": {"type": "string"},
            },
            "required": ["task", "verdict"],
        },
    },
    {
        "name": "log_experiment",
        "description": "Atomically write an Obsidian experiment card exp_NNN_<slug>.md with YAML frontmatter; "
                       "optionally distill a dead-end lesson into DEAD_ENDS.md.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "title": {"type": "string"},
                "slug": {"type": "string"},
                "agent": {"type": "string"},
                "branch": {"type": "string"},
                "suite": {"type": "string"},
                "target_kernel": {"type": "string"},
                "bottleneck": {"type": "string"},
                "verdict": {"type": "string"},
                "base_median": {"type": "number"},
                "cand_median": {"type": "number"},
                "speedup": {"type": "number"},
                "drift_pct": {"type": "number"},
                "pairs": {"type": "integer"},
                "metric": {"type": "string"},
                "note": {"type": "string"},
                "hypothesis": {"type": "string"},
                "lesson": {"type": "string"},
                "dead_end": {"type": "boolean"},
                "append_lesson": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "files": {"type": "string"},
                "commit": {"type": "string"},
            },
            "required": ["task"],
        },
    },
]


def call_tool(name: str, args: dict) -> dict:
    if name == "submit_benchmark":
        payload = {k: args[k] for k in ("suite", "note", "agent", "pairs", "unit_gates",
                                        "validate", "worktree") if k in args}
        sub = http_json("POST", "/submit", payload)
        jid = sub["job_id"]
        deadline = time.time() + float(args.get("timeout_s", 1800))
        while time.time() < deadline:
            job = http_json("GET", f"/job/{jid}")
            if job.get("status") == "done":
                return job.get("result") or {}
            time.sleep(1.0)
        return {"error": "timeout waiting for job", "job_id": jid}
    if name == "read_leaderboard":
        n = int(args.get("n", 20))
        return http_json("GET", f"/leaderboard?n={n}")
    if name == "bench_queue_status":
        return {"queue": http_json("GET", "/queue"), "health": http_json("GET", "/health")}
    if name == "board_claim":
        return http_json("POST", "/board/claim", args)
    if name == "board_finish":
        return http_json("POST", "/board/finish", args)
    if name == "log_experiment":
        return http_json("POST", "/experiment/log", args)
    raise ValueError(f"Unknown tool: {name}")


def handle(msg: dict) -> dict | None:
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "bench_manager", "version": "1.0.0"},
            },
        }
    if method in ("notifications/initialized", "initialized"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            result = call_tool(name, args)
            return {
                "jsonrpc": "2.0", "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, separators=(",", ":"))}],
                    "isError": False,
                },
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0", "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(
                        {"error": f"{type(e).__name__}: {e}"})}],
                    "isError": True,
                },
            }
    if mid is None:
        return None
    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as e:
            out = {"jsonrpc": "2.0", "id": None,
                   "error": {"code": -32700, "message": f"Parse error: {e}"}}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
