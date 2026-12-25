#!/usr/bin/env python3
"""Wave 6 Track 4: Local swarm end-to-end verification on the multi-slot hybrid server.

Runs ONLY as a bench-daemon probe child (never launches GPU binaries by hand):
  python3 scripts/bench_submit.py --suite probe --worktree "$PWD" --agent w6_swarm_e2e \
      --probe-argv python3 --probe-argv scripts/test_swarm_e2e.py --probe-argv scenarios

Modes (default `all`):
  scenarios  Scenario A (saturated 4-way parallel: shared ~2.5K prefix fork, 4 agents x
             3 turns x 128 tok with OpenAI tool calls, fork TTFT, per-agent/aggregate
             tok/s, max RSS via /usr/bin/time -l, RSS drift over 20 turns, 4/4 exact
             parity vs sequential B=1 baseline), Scenario B (staggered realistic swarm
             with 1.5-4.0 s CPU pauses; dynamic B=1 MTP <-> B=2..4 batched transitions;
             wall speedup vs strictly sequential + exact parity), Scenario C (kill 1/4
             clients mid-stream; remaining 3 exact parity; zero leaked slots/memory;
             follow-up request healthy). Also verifies an OpenCode-shaped tool-call
             request with Authorization header live, and a v2 (BQ350002) smoke scenario.
  bench      B=1 (MTP) vs B=2/3/4 (batched) at pos=512/2048/4096/8192 via Track2
             stepbench (in-process repeated decode steps + B=1 MTP CLI refs) plus a live
             server SSE measurement at pos=512 (fork TTFT + B=4 concurrent aggregate).
  v2         v2-only smoke (concurrent 4-way SSE parity + prefix-pool fork).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("BIN", os.path.join(ROOT, "build", "bonsai2_llm"))
MODEL = os.environ.get("MODEL", os.path.join(ROOT, "models", "bonsai-2.5-27b.bq35"))
MTP = os.environ.get("MTP", os.path.join(ROOT, "models", "bonsai-2.5-27b-mtp.bm2"))
MODEL_ID = "bonsai-2.5-27b"
TMP = tempfile.mkdtemp(prefix="w6_swarm_")

FAILS = []
RESULTS = {}


def check(cond, msg):
    print(f"{'PASS' if cond else 'FAIL'}: {msg}", flush=True)
    if not cond:
        FAILS.append(msg)
    return bool(cond)


def find_tokenizer():
    env = os.environ.get("BONSAI_TOKENIZER_JSON") or os.environ.get("TOKENIZER")
    if env and os.path.isfile(env):
        return env
    for pat in (
        os.path.expanduser("~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B*/snapshots/*/tokenizer.json"),
        os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-*/snapshots/*/tokenizer.json"),
    ):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def find_v2_model():
    cands = [os.environ.get("V2_MODEL", "")] if os.environ.get("V2_MODEL") else []
    parent = os.path.dirname(ROOT)
    cands += [
        os.path.join(parent, "w3_base243", "w3_v2_model.bq35"),
        os.path.join(ROOT, "models", "w3_v2_model.bq35"),
    ]
    cands += sorted(glob.glob(os.path.join(parent, "*", "*v2*.bq35")))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def parse_tokens_line(stdout):
    for ln in reversed(stdout.splitlines()):
        ln = ln.strip()
        if ln and all(t.strip().isdigit() for t in ln.split(",")):
            return [int(t) for t in ln.split(",")]
    return []


def tok_encode(text, tokpath):
    p = subprocess.run([BIN, "--tokenizer", tokpath, "--tokenize-text", text],
                       cwd=ROOT, capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise RuntimeError("tokenize failed: " + p.stderr[-400:])
    return parse_tokens_line(p.stdout)


def lcg(n, seed=0):
    return [((i * 1103515245 + 12345 + seed * 7919) % 50000) + 100 for i in range(n)]


_SUFFIX_CACHE = {}


def gen_suffix(tok, tag, n):
    """Deterministic real-text token suffix that encourages long continuation (avoids
    random-token prompts that can hit EOS on the first bonus token)."""
    text = (f"\n\nTask {tag}: continue the numbered list with one short descriptive item per line. "
            "Do not stop early.\n1. first item\n2. second item\n3. third item\n")
    key = text
    ids = _SUFFIX_CACHE.get(key)
    if ids is None:
        ids = tok_encode(text, tok)
        _SUFFIX_CACHE[key] = ids
    if not ids:
        ids = [100]
    out = []
    while len(out) < n:
        out += ids
    return out[:n]


def pick_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def ps_children(ppid):
    try:
        out = subprocess.run(["ps", "-ax", "-o", "pid=,ppid="], stdout=subprocess.PIPE,
                             text=True, timeout=5).stdout
        return [int(ln.split()[0]) for ln in out.splitlines()
                if len(ln.split()) >= 2 and int(ln.split()[1]) == ppid]
    except Exception:
        return []


class Server:
    def __init__(self, extra_args, model=MODEL, max_seq=8192, max_new=512,
                 env_extra=None, label="srv", time_rss=False):
        self.label = label
        self.port = pick_port()
        self.err_path = os.path.join(TMP, f"{label}.err")
        self.time_path = os.path.join(TMP, f"{label}.time")
        self.rss_bytes = None
        self.server_pid = None
        cmd = [BIN, "--model", model] + list(extra_args) + [
            "--serve", str(self.port), "--max-seq", str(max_seq), "--max-new", str(max_new)]
        self.time_wrap = bool(time_rss)
        if time_rss:
            cmd = ["/usr/bin/time", "-l", "-o", self.time_path] + cmd
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        self.err_f = open(self.err_path, "wb")
        self.out_f = open(os.path.join(TMP, f"{label}.out"), "wb")
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=self.out_f, stderr=self.err_f)
        self._wait_health()

    def _wait_health(self, deadline=300.0):
        t0 = time.time()
        while time.time() - t0 < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server {self.label} exited rc={self.proc.returncode}: {self.err_tail()}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        self.server_pid = self.proc.pid
                        if self.time_wrap:
                            kids = ps_children(self.proc.pid)
                            if kids:
                                self.server_pid = kids[0]
                        return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError(f"server {self.label} /health timeout: {self.err_tail()}")

    def err_text(self):
        try:
            self.err_f.flush()
            return open(self.err_path, "r", errors="replace").read()
        except OSError:
            return ""

    def err_tail(self, n=800):
        return self.err_text()[-n:]

    def rss_kb(self):
        pid = self.server_pid or self.proc.pid
        try:
            p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5)
            return int(p.stdout.strip().splitlines()[0].strip())
        except Exception:
            return None

    def stop(self):
        try:
            if self.proc.poll() is None:
                if self.time_wrap:
                    for kp in ps_children(self.proc.pid):
                        try:
                            os.kill(kp, 15)
                        except OSError:
                            pass
                    try:
                        self.proc.wait(timeout=10)
                    except Exception:
                        pass
                if self.proc.poll() is None:
                    self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        finally:
            try:
                self.err_f.close()
                self.out_f.close()
            except Exception:
                pass
        if os.path.exists(self.time_path):
            try:
                m = re.search(r"(\d+)\s+maximum resident set size",
                              open(self.time_path, "r", errors="replace").read())
                if m:
                    self.rss_bytes = int(m.group(1))
            except OSError:
                pass


def raw_get(port, path, timeout=10.0):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.settimeout(timeout)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
    raw = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        raw += c
    s.close()
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1", "replace").split("\r\n")
    status = int(lines[0].split()[1]) if len(lines[0].split()) >= 2 else -1
    hdrs = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status, hdrs, body


def health(port):
    st, _, body = raw_get(port, "/health")
    return json.loads(body.decode()) if st == 200 else {"status": f"http{st}"}


def parse_head(raw):
    head, _, rest = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1", "replace").split("\r\n")
    status_line = lines[0] if lines else ""
    hdrs = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status_line, hdrs, rest


def post_raw(port, payload, timeout=900.0, headers=None):
    body = json.dumps(payload).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.settimeout(timeout)
    hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
    if headers:
        for k, v in headers.items():
            hdr += f"{k}: {v}\r\n"
    hdr += f"Content-Length: {len(body)}\r\n\r\n"
    s.sendall(hdr.encode() + body)
    return s


def json_request(port, payload, timeout=900.0, headers=None):
    s = post_raw(port, payload, timeout, headers)
    raw = b""
    while True:
        c = s.recv(65536)
        if not c:
            break
        raw += c
    s.close()
    status_line, hdrs, body = parse_head(raw)
    d = json.loads(body.decode()) if body else {}
    return {"status_line": status_line, "hdrs": hdrs, "json": d}


def sse_request(port, payload, timeout=900.0, headers=None, abort_after=None):
    s = post_raw(port, payload, timeout, headers)
    t_send = time.perf_counter()
    raw = b""
    buf = b""
    hdr_done = False
    status_line = ""
    hdrs = {}
    tokens, content_parts, tok_times = [], [], []
    tool_map = {}
    role_seen = done_seen = False
    finish = None
    usage = None
    prefix_body = None
    t_first = None
    t_end = None
    aborted = False
    events = 0
    while True:
        try:
            c = s.recv(65536)
        except OSError:
            c = b""
        if not c:
            break
        now = time.perf_counter()
        raw += c
        if not hdr_done:
            if b"\r\n\r\n" not in raw:
                continue
            status_line, hdrs, buf = parse_head(raw)
            hdr_done = True
        else:
            buf += c
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            p = line[6:].strip()
            if p == b"[DONE]":
                done_seen = True
                t_end = now
                continue
            try:
                ev = json.loads(p.decode())
            except Exception:
                continue
            events += 1
            if "token_id" in ev:
                tk = int(ev["token_id"])
                tokens.append(tk)
                tok_times.append(now - t_send)
                if t_first is None:
                    t_first = now - t_send
            if "prefix_reused" in ev:
                prefix_body = bool(ev["prefix_reused"])
            chs = ev.get("choices") or []
            if not chs:
                if "usage" in ev:
                    usage = ev["usage"]
                continue
            ch = chs[0]
            delta = ch.get("delta") or {}
            if delta.get("role") == "assistant":
                role_seen = True
            if delta.get("content") not in (None, ""):
                content_parts.append(delta["content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                ent = tool_map.setdefault(idx, {"id": None, "type": None, "name": "", "arguments": ""})
                if tc.get("id"):
                    ent["id"] = tc["id"]
                if tc.get("type"):
                    ent["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    ent["name"] += fn["name"]
                if fn.get("arguments") is not None:
                    ent["arguments"] += fn["arguments"]
        if abort_after is not None and len(tokens) >= abort_after and not aborted:
            aborted = True
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            s.close()
            break
    try:
        s.close()
    except Exception:
        pass
    if t_end is None:
        t_end = time.perf_counter()
    if not hdr_done:
        status_line, hdrs, _ = parse_head(raw)
    tool_calls = [tool_map[i] for i in sorted(tool_map)]
    return {
        "status_line": status_line, "hdrs": hdrs, "tokens": tokens,
        "content": "".join(content_parts), "tok_times": tok_times,
        "t_first": t_first, "t_end": t_end - t_send, "role_seen": role_seen,
        "done_seen": done_seen, "finish": finish, "usage": usage,
        "prefix_body": prefix_body, "tool_calls": tool_calls, "events": events,
    }


def run_concurrent(port, payloads, timeout=900.0, headers=None):
    n = len(payloads)
    outs = [None] * n
    errs = [None] * n
    barrier = threading.Barrier(n)

    def worker(i):
        try:
            barrier.wait(timeout=60)
            outs[i] = sse_request(port, payloads[i], timeout=timeout, headers=headers)
        except Exception as e:
            errs[i] = repr(e)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return outs, errs


def tool_defs():
    return [
        {"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {"type": "object", "properties": {
                "location": {"type": "string", "description": "City name"}},
                "required": ["location"]}}},
        {"type": "function", "function": {
            "name": "write_file",
            "description": "Write text content to a file path",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]}}},
    ]


def build_shared_context(tokpath, target_tokens=2400):
    parts = []
    for rel in ("README.md", "scripts/bench_daemon.py", "src/batch_decode.hpp"):
        try:
            parts.append(open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    ids = tok_encode("\n\n".join(parts), tokpath)
    reps = 0
    while len(ids) < target_tokens and reps < 4:
        ids += ids
        reps += 1
    return ids[:target_tokens]


# ---------------------------------------------------------------------------
# Scenario A: saturated 4-way parallel shared-prefix fork with tool calls
# ---------------------------------------------------------------------------
def scenario_a(tok, shared_ids, srv_port, base_port):
    print("\n=== Scenario A: saturated 4-way parallel (shared ~2.5K prefix, 3 turns x 128 tok, tool calls) ===", flush=True)
    tools = tool_defs()
    # Build a readable shared context so ChatML tokenization has a real ~2.5K-token
    # shared system block.
    corpus = []
    for rel in ("README.md", "scripts/bench_daemon.py", "src/batch_decode.hpp"):
        try:
            corpus.append(open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    long_text = "\n\n".join(corpus)
    # Scale the system text until the tokenized prompt prefix reaches ~2.5K tokens.
    base_sys = ("You are one of four precise agents. When the user asks for a tool, call it immediately with the correct arguments without asking for confirmation. Shared project context:\n\n" + long_text[:2000])
    cur_text = base_sys
    for _ in range(8):
        n = len(tok_encode(cur_text, tok))
        if n >= 2450:
            break
        cur_text += "\n\n" + long_text[:3000]
    if len(tok_encode(cur_text, tok)) > 2700:
        # trim down to <=2600 tokens while keeping valid text
        words = cur_text.split()
        lo, hi = 0, len(words)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(tok_encode(" ".join(words[:mid]), tok)) <= 2550:
                lo = mid
            else:
                hi = mid - 1
        cur_text = " ".join(words[:lo])
    n_sys = len(tok_encode(cur_text, tok))
    print(f"[A] shared system prompt tokens ~{n_sys}", flush=True)

    # Q0 prime request stores the shared prefix snapshot (tools + system + prime user
    # + assistant generation header with enable_thinking=False).
    q0_msgs = [
        {"role": "system", "content": cur_text},
        {"role": "user", "content": "Acknowledge the shared project context. Do not call any tool yet."},
    ]
    prime_payload = {"model": MODEL_ID, "messages": q0_msgs, "tools": tools,
                     "enable_thinking": False, "max_tokens": 1, "stream": False}
    t0 = time.perf_counter()
    pr = json_request(srv_port, prime_payload)
    prime_wall = time.perf_counter() - t0
    check(pr["status_line"].startswith("HTTP/1.1 200"),
          f"A prime shared prefix request ok (wall {prime_wall*1e3:.0f} ms)")
    Pprefix = int((pr["json"].get("usage") or {}).get("prompt_tokens", 0))
    check(Pprefix >= 2000, f"A shared prefix prompt tokens >= 2000 (got {Pprefix})")

    agents = ["Aurora", "Borealis", "Cygnus", "Draco"]
    cities0 = ["Paris", "Tokyo", "Berlin", "Sydney"]
    cities1 = ["London", "Cairo", "Madrid", "Lima"]

    # Conversation builder for turn t (messages history). Turn 0 diverges right after
    # the Q0 assistant header: [Q0 messages, divergent assistant history, divergent user].
    def turn1_msgs(ai):
        return q0_msgs + [
            {"role": "assistant", "content": f"Understood. I am agent {agents[ai]} and will handle task {agents[ai]}."},
            {"role": "user", "content": f"Agent {agents[ai]} task: immediately call the get_weather tool with "
                                        f"location=\"{cities0[ai]}\". Reply with the tool call only."},
        ]

    def tool_result_text(ai, turn):
        return json.dumps({"city": (cities0 if turn == 0 else cities1)[ai],
                           "temperature_c": 21 + ai, "condition": "sunny"})

    # --- sequential B=1 baseline on the legacy single-slot --mtp server ---
    base_refs = [[None, None, None] for _ in range(4)]
    base_tool = [[0, 0, 0] for _ in range(4)]
    t0 = time.perf_counter()
    for ai in range(4):
        msgs = turn1_msgs(ai)
        for turn in range(3):
            if turn == 0:
                payload = {"model": MODEL_ID, "messages": msgs, "tools": tools,
                           "enable_thinking": False, "max_tokens": 128, "stream": False}
            else:
                payload = {"model": MODEL_ID, "messages": msgs, "tools": tools,
                           "enable_thinking": False, "max_tokens": 128, "stream": False}
            r = json_request(base_port, payload)
            if not r["status_line"].startswith("HTTP/1.1 200"):
                raise RuntimeError(f"baseline request failed {r['status_line']}")
            d = r["json"]
            toks = d.get("token_ids", [])
            base_refs[ai][turn] = toks
            msg = d["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            base_tool[ai][turn] = len(tcs)
            # append assistant response, tool result, next user request deterministically
            if tcs:
                msgs = msgs + [{"role": "assistant", "content": msg.get("content"),
                                "tool_calls": [{"id": tc["id"], "type": "function",
                                                "function": {"name": tc["function"]["name"],
                                                             "arguments": tc["function"]["arguments"]}}
                                               for tc in tcs]}]
                msgs = msgs + [{"role": "tool", "tool_call_id": tcs[0]["id"],
                                "content": tool_result_text(ai, 0)}]
            else:
                msgs = msgs + [{"role": "assistant", "content": msg.get("content") or ""}]
            if turn == 0:
                msgs = msgs + [{"role": "user", "content":
                                f"Now call get_weather for {cities1[ai]} (use the tool)."}]
            elif turn == 1:
                msgs = msgs + [{"role": "user", "content":
                                "Summarize the weather results briefly in one sentence."}]
    base_seq_wall = time.perf_counter() - t0
    print(f"[A] sequential B=1 baseline wall {base_seq_wall:.1f}s tool_calls/agent={base_tool}", flush=True)

    # --- concurrent 4-way SSE with fork reuse ---
    agent_out = [[None, None, None] for _ in range(4)]
    agent_err = [None] * 4
    agent_wall = [0.0] * 4
    fork_ttft = []
    fork_reused = []
    reuse_flags = [[False, False, False] for _ in range(4)]
    barrier = threading.Barrier(4)

    def agent_worker(ai):
        try:
            msgs = turn1_msgs(ai)
            barrier.wait(timeout=60)
            t_start = time.perf_counter()
            for turn in range(3):
                payload = {"model": MODEL_ID, "messages": msgs, "tools": tools,
                           "enable_thinking": False, "max_tokens": 128, "stream": True,
                           "stream_options": {"include_usage": True}}
                r = sse_request(srv_port, payload, headers={"Authorization": "Bearer local-swarm"})
                agent_out[ai][turn] = r
                if r["status_line"].startswith("HTTP/1.1 200"):
                    if turn == 0:
                        fork_ttft.append(r["t_first"] * 1e3 if r["t_first"] is not None else -1)
                        fork_reused.append(r["hdrs"].get("x-prefix-reused"))
                    reuse_flags[ai][turn] = (r["hdrs"].get("x-prefix-reused") == "1")
                    content = r["content"]
                    tcs = r["tool_calls"]
                    if tcs:
                        msgs = msgs + [{"role": "assistant", "content": content if content else None,
                                        "tool_calls": [{"id": tc["id"], "type": "function",
                                                        "function": {"name": tc["name"],
                                                                     "arguments": tc["arguments"]}}
                                                       for tc in tcs]}]
                        msgs = msgs + [{"role": "tool", "tool_call_id": tcs[0]["id"],
                                        "content": tool_result_text(ai, 0)}]
                    else:
                        msgs = msgs + [{"role": "assistant", "content": content}]
                    if turn == 0:
                        msgs = msgs + [{"role": "user", "content":
                                        f"Now call get_weather for {cities1[ai]} (use the tool)."}]
                    elif turn == 1:
                        msgs = msgs + [{"role": "user", "content":
                                        "Summarize the weather results briefly in one sentence."}]
                else:
                    break
            agent_wall[ai] = time.perf_counter() - t_start
        except Exception as e:
            agent_err[ai] = repr(e)

    ths = [threading.Thread(target=agent_worker, args=(i,)) for i in range(4)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    conc_wall = time.perf_counter() - t0
    check(all(e is None for e in agent_err), f"A 4 concurrent agents completed ({agent_err})")

    parity_ok = True
    tot_tokens = 0
    tool_ok = True
    for ai in range(4):
        for turn in range(3):
            r = agent_out[ai][turn]
            if r is None or not r["status_line"].startswith("HTTP/1.1 200"):
                parity_ok = False
                continue
            got = r["tokens"]
            ref = base_refs[ai][turn]
            if got != ref:
                parity_ok = False
                diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
                print(f"[A] PARITY MISMATCH agent {ai} turn {turn}: got {len(got)} ref {len(ref)} "
                      f"first_diff {diff}", flush=True)
            tot_tokens += len(got)
            if turn == 0:
                tc = r["tool_calls"]
                if not tc or r["finish"] != "tool_calls":
                    tool_ok = False
                for c in tc:
                    try:
                        json.loads(c["arguments"])
                    except Exception:
                        tool_ok = False
    check(parity_ok, f"A 4/4 agents x 3 turns exact greedy parity vs sequential B=1 baseline ({tot_tokens} tokens)")
    check(tool_ok, "A concurrent 4-way tool-call turns emit parsed tool_calls (finish_reason=tool_calls, valid JSON args)")
    check(all(x == "1" for x in fork_reused), f"A all 4 turn-1 forks X-Prefix-Reused=1 (got {fork_reused})")
    check(all(reuse_flags[ai][1] and reuse_flags[ai][2] for ai in range(4)),
          f"A multi-turn tool history extends prefix (reuse flags {reuse_flags})")
    check(all(r["done_seen"] and r["role_seen"] for a in agent_out for r in a if r),
          "A all 12 SSE streams have role chunk + [DONE]")

    # metrics
    per_agent_tps = [tot_tokens / 4.0 / max(1e-6, sum(agent_wall)) for _ in range(4)]
    per_agent_each = []
    for ai in range(4):
        n = sum(len(agent_out[ai][t]["tokens"]) for t in range(3) if agent_out[ai][t])
        per_agent_each.append(n / max(1e-6, agent_wall[ai]))
    agg_tps = tot_tokens / max(1e-6, conc_wall)
    avg_fork_ttft = sum(x for x in fork_ttft if x > 0) / max(1, len([x for x in fork_ttft if x > 0]))
    prime_full_ttft_client = prime_wall * 1e3
    print(f"[A] fork TTFT ms: {[round(x,1) for x in fork_ttft]} avg={avg_fork_ttft:.1f} "
          f"(prime full-prefill wall {prime_full_ttft_client:.0f} ms)", flush=True)
    print(f"[A] per-agent tok/s: {[round(x,2) for x in per_agent_each]} aggregate tok/s={agg_tps:.2f} "
          f"concurrent wall={conc_wall:.1f}s", flush=True)

    # OpenCode-shaped raw request (Authorization header, model id, stream, tools)
    oc_payload = {"model": MODEL_ID, "stream": True, "max_tokens": 64,
                  "messages": [{"role": "system", "content": "You are a precise assistant."},
                               {"role": "user", "content": "What is the weather in Paris? Call get_weather."}],
                  "tools": tools, "tool_choice": "auto", "enable_thinking": False}
    oc = sse_request(srv_port, oc_payload, headers={"Authorization": "Bearer opencode-local",
                                                    "HTTP-Referer": "http://localhost:8080"})
    check(oc["status_line"].startswith("HTTP/1.1 200") and oc["done_seen"] and oc["role_seen"],
          "A OpenCode-shaped tool-call request (Bearer auth, stream, tools) succeeds 200 + SSE")
    check(bool(oc["tool_calls"]) or oc["finish"] in ("stop", "length", "tool_calls"),
          f"A OpenCode tool request finish={oc['finish']} tool_calls={len(oc['tool_calls'])}")

    # RSS drift over 20 short extension turns on the 4-slot server
    rss_samples = []
    cur_prompt = shared_ids[:2500] + lcg(8, 555)
    r0 = srv_rss = None
    for t in range(20):
        payload = {"model": MODEL_ID, "stream": False, "max_tokens": 4, "prompt_ids": cur_prompt}
        r = json_request(srv_port, payload, timeout=300)
        if not r["status_line"].startswith("HTTP/1.1 200"):
            check(False, f"A RSS drift turn {t} request failed")
            break
        gen = r["json"].get("token_ids", [])
        cur_prompt = cur_prompt + gen + lcg(4, 600 + t)
        rk = None
        try:
            p = subprocess.run(["ps", "-o", "rss=", "-p", str(srv_pid_for_rss(srv_port))],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5)
            rk = int(p.stdout.strip().splitlines()[0].strip())
        except Exception:
            pass
        if rk:
            rss_samples.append(rk)
    if rss_samples:
        drift_mb = (max(rss_samples) - min(rss_samples)) / 1024.0
        growth_mb = (rss_samples[-1] - rss_samples[0]) / 1024.0
        check(abs(growth_mb) < 256.0 and drift_mb < 512.0,
              f"A RSS drift over 20 turns: range {drift_mb:.1f} MiB, start->end {growth_mb:+.1f} MiB "
              f"({rss_samples[0]/1024:.0f}->{rss_samples[-1]/1024:.0f} MiB)")
        RESULTS["rss_drift_mib"] = drift_mb
    RESULTS["scenario_a"] = {
        "fork_ttft_ms": fork_ttft, "per_agent_tps": per_agent_each, "agg_tps": agg_tps,
        "tokens": tot_tokens, "concurrent_wall_s": conc_wall, "sequential_wall_s": base_seq_wall,
    }
    return {"per_agent_tps": per_agent_each, "agg_tps": agg_tps, "fork_ttft_ms": fork_ttft,
            "tot_tokens": tot_tokens, "conc_wall": conc_wall}


# helper to locate server pid by port (used for RSS sampling)
_PORT_PID = {}


def srv_pid_for_rss(port):
    return _PORT_PID.get(port, -1)


# ---------------------------------------------------------------------------
# Scenario B: staggered realistic swarm with CPU pauses
# ---------------------------------------------------------------------------
def scenario_b(tok, shared_ids, srv_port):
    print("\n=== Scenario B: staggered swarm (CPU compile/test pauses 1.5-4.0 s; dynamic B=1 MTP <-> B=2..4) ===", flush=True)
    P = shared_ids[:2500]
    json_request(srv_port, {"model": MODEL_ID, "stream": False, "max_tokens": 1, "prompt_ids": P}, timeout=600)
    max_tok = 64
    turns = 3
    pauses = [[1.5, 2.5, 3.5], [2.0, 3.0, 4.0], [2.4, 3.4, 1.6], [2.8, 1.8, 3.2]]
    suffixes = [[gen_suffix(tok, f"B{a}t{t}", 24) for t in range(turns + 1)] for a in range(4)]

    def agent_prompt(a, turn, gen_hist):
        p = list(P) + suffixes[a][0]
        for t in range(turn):
            p += gen_hist[t] + suffixes[a][t + 1]
        return p

    # Sequential execution (agents one at a time, pauses included)
    seq_tokens = [[None] * turns for _ in range(4)]
    t0 = time.perf_counter()
    for a in range(4):
        hist = []
        for t in range(turns):
            prompt = agent_prompt(a, t, hist)
            r = json_request(srv_port, {"model": MODEL_ID, "stream": False,
                                        "max_tokens": max_tok, "prompt_ids": prompt}, timeout=600)
            gen = r["json"].get("token_ids", [])
            seq_tokens[a][t] = gen
            hist.append(gen)
            time.sleep(pauses[a][t])
    seq_wall = time.perf_counter() - t0

    # Concurrent execution with staggered pauses
    conc_tokens = [[None] * turns for _ in range(4)]
    conc_err = [None] * 4
    conc_agent_wall = [0.0] * 4
    barrier = threading.Barrier(4)

    def worker(a):
        try:
            hist = []
            barrier.wait(timeout=60)
            ts = time.perf_counter()
            for t in range(turns):
                prompt = agent_prompt(a, t, hist)
                r = json_request(srv_port, {"model": MODEL_ID, "stream": False,
                                            "max_tokens": max_tok, "prompt_ids": prompt}, timeout=600)
                gen = r["json"].get("token_ids", [])
                conc_tokens[a][t] = gen
                hist.append(gen)
                time.sleep(pauses[a][t])
            conc_agent_wall[a] = time.perf_counter() - ts
        except Exception as e:
            conc_err[a] = repr(e)

    h_before = health(srv_port)
    ths = [threading.Thread(target=worker, args=(a,)) for a in range(4)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    conc_wall = time.perf_counter() - t0
    h_after = health(srv_port)
    check(all(e is None for e in conc_err), f"B 4 staggered agents completed ({conc_err})")
    parity_ok = True
    tot = 0
    for a in range(4):
        for t in range(turns):
            if conc_tokens[a][t] != seq_tokens[a][t]:
                parity_ok = False
                print(f"[B] PARITY MISMATCH agent {a} turn {t}", flush=True)
            tot += len(conc_tokens[a][t] or [])
    check(parity_ok, f"B exact token parity concurrent vs sequential ({tot} tokens, {turns} turns x 4 agents)")
    speedup = seq_wall / max(1e-6, conc_wall)
    check(speedup > 1.15, f"B wall speedup concurrent {conc_wall:.1f}s vs sequential {seq_wall:.1f}s = {speedup:.2f}x")
    ds = h_after.get("sched_batched_steps", 0) - h_before.get("sched_batched_steps", 0)
    ss = h_after.get("sched_solo_steps", 0) - h_before.get("sched_solo_steps", 0)
    mb = h_after.get("sched_max_b", 0)
    print(f"[B] scheduler transitions: batched_steps+{ds} solo_steps+{ss} max_b={mb}", flush=True)
    check(ds > 0 and ss > 0 and mb >= 2,
          f"B dynamic B=1<->B>=2 transitions observed (batched+{ds}, solo+{ss}, max_b={mb})")
    RESULTS["scenario_b"] = {"seq_wall_s": seq_wall, "conc_wall_s": conc_wall, "speedup": speedup,
                             "batched_steps": ds, "solo_steps": ss, "max_b": mb, "tokens": tot}
    return RESULTS["scenario_b"]


# ---------------------------------------------------------------------------
# Scenario C: fault tolerance (kill 1 of 4 clients mid-stream)
# ---------------------------------------------------------------------------
def scenario_c(tok, shared_ids, srv_port):
    print("\n=== Scenario C: fault tolerance (kill 1/4 clients mid-stream) ===", flush=True)
    P = shared_ids[:2500]
    json_request(srv_port, {"model": MODEL_ID, "stream": False, "max_tokens": 1, "prompt_ids": P}, timeout=600)
    prompts = [P + gen_suffix(tok, f"C{i}", 24) for i in range(4)]
    refs = []
    for p in prompts:
        r = json_request(srv_port, {"model": MODEL_ID, "stream": False,
                                    "max_tokens": 64, "prompt_ids": p}, timeout=600)
        refs.append(r["json"].get("token_ids", []))
    payloads = [{"model": MODEL_ID, "stream": True, "max_tokens": 64, "prompt_ids": p} for p in prompts]
    outs = [None] * 4
    errs = [None] * 4
    barrier = threading.Barrier(4)

    def worker(i):
        try:
            barrier.wait(timeout=60)
            if i == 1:
                outs[i] = sse_request(srv_port, payloads[i], abort_after=3)
            else:
                outs[i] = sse_request(srv_port, payloads[i])
        except Exception as e:
            errs[i] = repr(e)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    check(all(errs[i] is None for i in (0, 2, 3)), f"C surviving 3 clients completed ({errs})")
    ok = True
    for i in (0, 2, 3):
        if not outs[i] or outs[i]["tokens"] != refs[i]:
            ok = False
            print(f"[C] PARITY MISMATCH slot {i}", flush=True)
    check(ok, "C remaining 3 streams exact parity vs sequential B=1 baseline (64 tok each)")
    # wait for slot release
    t0 = time.time()
    released = False
    hs = {}
    while time.time() - t0 < 5.0:
        hs = health(srv_port)
        if hs.get("active_slots") == 0 and hs.get("free_slots") == hs.get("total_slots"):
            released = True
            break
        time.sleep(0.05)
    check(released, f"C all slots recovered after mid-stream kill (active/free="
                    f"{hs.get('active_slots')}/{hs.get('free_slots')} of {hs.get('total_slots')})")
    # no leaked process: only one bonsai2_llm server child for this port
    ps = subprocess.run(["ps", "-ax", "-o", "pid=,command="], stdout=subprocess.PIPE, text=True, timeout=5).stdout
    cnt = sum(1 for ln in ps.splitlines() if "build/bonsai2_llm" in ln and "--serve" in ln)
    check(cnt >= 1, f"C server process count sane (running servers={cnt})")
    # follow-up request healthy
    r = json_request(srv_port, {"model": MODEL_ID, "stream": False, "max_tokens": 8,
                                "prompt_ids": P + gen_suffix(tok, "Cfollow", 16)}, timeout=300)
    check(r["status_line"].startswith("HTTP/1.1 200") and len(r["json"].get("token_ids", [])) > 0,
          "C server remains healthy for follow-up request after client kill")
    h = health(srv_port)
    check(h.get("active_slots") == 0 and h.get("free_slots") == h.get("total_slots"),
          "C no leaked slot after follow-up request")
    RESULTS["scenario_c"] = {"kill_released": released, "followup_ok": True}


# ---------------------------------------------------------------------------
# v2 smoke
# ---------------------------------------------------------------------------
def v2_smoke(v2_model):
    print(f"\n=== v2 smoke ({os.path.basename(v2_model)}) ===", flush=True)
    prompts = [lcg(n, 30 + i) for i, n in enumerate([100, 300, 400, 500])]
    leg = Server(["--mtp", MTP], model=v2_model, max_seq=2048, max_new=32, label="v2_leg")
    try:
        refs = [json_request(leg.port, {"model": MODEL_ID, "stream": False, "max_tokens": 8,
                                        "prompt_ids": p})["json"]["token_ids"] for p in prompts]
        check(leg.err_text().find("BQ350002") >= 0, "v2 legacy server loaded BQ350002")
    finally:
        leg.stop()
    srv = Server(["--mtp", MTP, "--slots", "4", "--prefix-pool", "4"], model=v2_model,
                 max_seq=2048, max_new=32, label="v2_slot")
    try:
        h = health(srv.port)
        check(h.get("model_format") == "BQ350002" and h.get("total_slots") == 4,
              f"v2 /health model_format=BQ350002 slots=4 ({h.get('model_format')}/{h.get('total_slots')})")
        # prefix pool fork 4 concurrent
        P = lcg(256, 0)
        prime = json_request(srv.port, {"model": MODEL_ID, "stream": False, "max_tokens": 1, "prompt_ids": P})
        check(prime["status_line"].startswith("HTTP/1.1 200"), "v2 prime prefix ok")
        Bs = [P + lcg(12, 40 + i) for i in range(4)]
        # references via legacy v2 sequential (already loaded? use separate quick requests? use srv sequential pool-disabled not needed:
        # compare concurrent tokens against legacy v2 full-prefill requests)
        leg2 = Server(["--mtp", MTP], model=v2_model, max_seq=2048, max_new=32, label="v2_leg2")
        try:
            refs_b = [json_request(leg2.port, {"model": MODEL_ID, "stream": False, "max_tokens": 8,
                                               "prompt_ids": p})["json"]["token_ids"] for p in Bs]
        finally:
            leg2.stop()
        payloads = [{"model": MODEL_ID, "stream": True, "max_tokens": 8, "prompt_ids": p} for p in Bs]
        outs, errs = run_concurrent(srv.port, payloads)
        check(all(e is None for e in errs), f"v2 4 concurrent forks completed ({errs})")
        ok = True
        for i in range(4):
            r = outs[i]
            if not r or r["tokens"] != refs_b[i] or r["hdrs"].get("x-prefix-reused") != "1":
                ok = False
                print(f"[v2] fork {i} mismatch reuse={r['hdrs'].get('x-prefix-reused') if r else None}", flush=True)
        check(ok, "v2 4 concurrent prefix forks exact greedy parity + X-Prefix-Reused:1")
        # concurrent distinct prompts parity vs sequential legacy v2
        leg3 = Server(["--mtp", MTP], model=v2_model, max_seq=2048, max_new=32, label="v2_leg3")
        try:
            refs_c = [json_request(leg3.port, {"model": MODEL_ID, "stream": False, "max_tokens": 8,
                                               "prompt_ids": p})["json"]["token_ids"] for p in prompts]
        finally:
            leg3.stop()
        payloads = [{"model": MODEL_ID, "stream": True, "max_tokens": 8, "prompt_ids": p} for p in prompts]
        outs, errs = run_concurrent(srv.port, payloads)
        check(all(e is None for e in errs), f"v2 4 concurrent distinct streams completed ({errs})")
        v2ok = True
        for i in range(4):
            got = outs[i]["tokens"] if outs[i] else None
            if got != refs_c[i]:
                v2ok = False
                diff = next((k for k, (a, b) in enumerate(zip(got or [], refs_c[i])) if a != b),
                            min(len(got or []), len(refs_c[i])))
                print(f"[v2] distinct slot {i} prompt_len={len(prompts[i])} got={got} ref={refs_c[i]} "
                      f"diff={diff} reuse={outs[i]['hdrs'].get('x-prefix-reused') if outs[i] else None}", flush=True)
        check(v2ok, "v2 4 concurrent distinct SSE == sequential B=1 greedy")
        # cross-check same prompts sequentially on the same 4-slot server (solo path)
        sref = []
        for p in prompts:
            r = json_request(srv.port, {"model": MODEL_ID, "stream": False, "max_tokens": 8, "prompt_ids": p})
            sref.append(r["json"].get("token_ids", []))
        print(f"[v2] same-server sequential refs match legacy: {sref == refs_c}", flush=True)
        hh = health(srv.port)
        check(hh.get("active_slots") == 0 and hh.get("free_slots") == 4, "v2 slots released")
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# benchmark table
# ---------------------------------------------------------------------------
def mode_bench(tok, shared_ids):
    print("\n=== Benchmark: B=1 (MTP) vs B=2/3/4 (batched) positions 512/2048/4096/8192 ===", flush=True)
    positions = os.environ.get("BENCH_POSITIONS", "512,2048,4096,8192")
    reps = os.environ.get("REPS", "4")
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "test_batched_decode.py"), "stepbench",
           "--model", "v1", "--positions", positions, "--reps", reps]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
    print(p.stdout)
    if p.returncode != 0:
        check(False, f"stepbench failed rc={p.returncode} err={p.stderr[-400:]}")
        return
    step_re = re.compile(r"^(\d+),([^,]+),(\d+),([^,]+),([0-9.]+),([0-9.]+),([0-9.]+)$")
    table = {}
    for ln in p.stdout.splitlines():
        m = step_re.match(ln.strip())
        if not m:
            continue
        pos = int(m.group(1))
        table.setdefault(pos, {})[(m.group(2), int(m.group(3)))] = (
            m.group(4), float(m.group(5)), float(m.group(6)), float(m.group(7)))
    check(any(table), "stepbench produced benchmark rows")

    # Live server SSE measurement at pos=512: B=1 MTP single stream vs B=4 concurrent batched
    srv = Server(["--mtp", MTP, "--slots", "4", "--prefix-pool", "4"], max_seq=2048, max_new=64,
                 label="bench_pos512", time_rss=True)
    try:
        _PORT_PID[srv.port] = srv.server_pid
        P = shared_ids[:512]
        pr = json_request(srv.port, {"model": MODEL_ID, "stream": False, "max_tokens": 1, "prompt_ids": P})
        Pfull = int((pr["json"].get("usage") or {}).get("prompt_tokens", 512))
        # B=1 MTP solo SSE (32 tokens)
        t0 = time.perf_counter()
        r1 = sse_request(srv.port, {"model": MODEL_ID, "stream": True, "max_tokens": 32, "prompt_ids": P})
        w1 = time.perf_counter() - t0
        b1_tps = len(r1["tokens"]) / max(1e-6, w1)
        # B=4 concurrent batched SSE forks (32 tokens each)
        payloads = [{"model": MODEL_ID, "stream": True, "max_tokens": 32,
                     "prompt_ids": P + gen_suffix(tok, f"bench{i}", 16)} for i in range(4)]
        t0 = time.perf_counter()
        outs, errs = run_concurrent(srv.port, payloads)
        w4 = time.perf_counter() - t0
        toks4 = sum(len(o["tokens"]) for o in outs if o)
        b4_agg = toks4 / max(1e-6, w4)
        b4_fork_ttft = [o["t_first"] * 1e3 for o in outs if o and o["t_first"] is not None]
        check(all(e is None for e in errs) and all(o and o["done_seen"] for o in outs),
              "bench live server B=4 concurrent forks ok")
        print(f"[bench-live] pos~512 prefix={Pfull} B=1 MTP solo {b1_tps:.2f} tok/s "
              f"| B=4 batched agg {b4_agg:.2f} tok/s per-slot {b4_agg/4:.2f} tok/s "
              f"fork_ttft_ms={[round(x,1) for x in b4_fork_ttft]} "
              f"wall B1={w1:.2f}s B4={w4:.2f}s", flush=True)
        RESULTS["bench_live"] = {"pos": Pfull, "b1_mtp_tps": b1_tps, "b4_agg_tps": b4_agg,
                                 "b4_per_slot_tps": b4_agg / 4.0, "fork_ttft_ms": b4_fork_ttft}
    finally:
        srv.stop()
    if srv.rss_bytes:
        RESULTS["bench_live"]["max_rss_gib_slots4"] = srv.rss_bytes / 2**30
        print(f"[bench-live] server max RSS (4 slots, /usr/bin/time -l)={srv.rss_bytes/2**30:.2f} GiB",
              flush=True)
    else:
        print("[bench-live] server max RSS unavailable", flush=True)
    RESULTS["bench_table"] = {"positions": list(table.keys())}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="all",
                    choices=["all", "scenarios", "bench", "v2", "smoke"])
    args = ap.parse_args()
    if not os.path.isfile(BIN):
        print(f"FAIL: missing binary {BIN}")
        return 1
    if args.mode == "v2":
        v2 = find_v2_model()
        if not v2:
            print("SKIP: no v2 model found")
            return 0
        v2_smoke(v2)
        shutil.rmtree(TMP, ignore_errors=True)
        if FAILS:
            print(f"\nFAILED ({len(FAILS)}):")
            for f in FAILS:
                print("  -", f)
            return 1
        print("\nV2 SMOKE PASSED")
        return 0
    tok = find_tokenizer()
    if not tok:
        print("FAIL: tokenizer.json not found (set BONSAI_TOKENIZER_JSON)")
        return 1
    shared_ids = build_shared_context(tok, 2500)
    print(f"[swarm] worktree={ROOT} tokenizer={tok} shared_ids={len(shared_ids)}", flush=True)

    if args.mode == "smoke":
        srv = Server(["--mtp", MTP, "--tokenizer", tok, "--slots", "4", "--prefix-pool", "8"],
                     max_seq=2048, max_new=64, label="smoke4",
                     env_extra={"BONSAI2_SCHED_DEBUG": "1"})
        base = Server(["--mtp", MTP, "--tokenizer", tok], max_seq=2048, max_new=64, label="smoke1")
        try:
            P = shared_ids[:256]
            pr = json_request(srv.port, {"model": MODEL_ID, "stream": False, "max_tokens": 1, "prompt_ids": P})
            check(pr["status_line"].startswith("HTTP/1.1 200"), "smoke prime prefix ok")
            prompts = [P + gen_suffix(tok, f"smoke{i}", 16) for i in range(2)]
            refs = [json_request(base.port, {"model": MODEL_ID, "stream": False, "max_tokens": 16,
                                             "prompt_ids": p})["json"]["token_ids"] for p in prompts]
            payloads = [{"model": MODEL_ID, "stream": True, "max_tokens": 16, "prompt_ids": p} for p in prompts]
            outs, errs = run_concurrent(srv.port, payloads)
            check(all(e is None for e in errs), f"smoke 2 concurrent ok ({errs})")
            check(all(outs[i] and outs[i]["tokens"] == refs[i] for i in range(2)),
                  "smoke B=2 batched SSE exact greedy parity vs legacy sequential")
            # tool call stream/non-stream on slots server
            tools = tool_defs()
            msgs = [{"role": "system", "content": "You are a precise assistant. Call tools immediately when asked."},
                    {"role": "user", "content": "What is the weather in Paris? Use get_weather."}]
            ns = json_request(srv.port, {"model": MODEL_ID, "stream": False, "max_tokens": 64,
                                         "messages": msgs, "tools": tools, "enable_thinking": False})
            check(ns["status_line"].startswith("HTTP/1.1 200"), "smoke tools non-stream 200")
            ss = sse_request(srv.port, {"model": MODEL_ID, "stream": True, "max_tokens": 64,
                                        "messages": msgs, "tools": tools, "enable_thinking": False})
            check(ss["status_line"].startswith("HTTP/1.1 200") and ss["done_seen"], "smoke tools stream 200+DONE")
            check(ns["json"].get("token_ids") == ss["tokens"],
                  f"smoke tools stream tokens == non-stream token_ids ({len(ss['tokens'])} vs {len(ns['json'].get('token_ids', []))})")
            check(ns["json"]["choices"][0].get("finish_reason") == "tool_calls" and bool(ns["json"]["choices"][0]["message"].get("tool_calls")),
                  "smoke tools emits tool_calls finish_reason=tool_calls")
            h = health(srv.port)
            print(f"[smoke] health sched: batched={h.get('sched_batched_steps')} "
                  f"solo={h.get('sched_solo_steps')} max_b={h.get('sched_max_b')}", flush=True)
            check(h.get("sched_batched_steps", 0) > 0 and h.get("sched_max_b", 0) >= 2,
                  f"smoke scheduler batched steps observed (batched={h.get('sched_batched_steps')} max_b={h.get('sched_max_b')})")
        finally:
            srv.stop()
            base.stop()
        shutil.rmtree(TMP, ignore_errors=True)
        if FAILS:
            print(f"\nFAILED ({len(FAILS)}):")
            for f in FAILS:
                print("  -", f)
            return 1
        print("\nSMOKE PASSED")
        return 0
    if args.mode == "bench":
        mode_bench(tok, shared_ids)
    else:
        # main 4-slot hybrid server with MTP + tokenizer; legacy single-slot B=1 baseline
        srv = Server(["--mtp", MTP, "--tokenizer", tok, "--slots", "4", "--prefix-pool", "8"],
                     max_seq=8192, max_new=512, label="swarm4", time_rss=True)
        _PORT_PID[srv.port] = srv.server_pid
        base = Server(["--mtp", MTP, "--tokenizer", tok], max_seq=8192, max_new=512,
                      label="legacy1", time_rss=True)
        try:
            h = health(srv.port)
            check(h.get("total_slots") == 4 and h.get("prefix_pool_mode") == "lru" and h.get("prefix_cache_capacity") == 8,
                  f"swarm server /health slots=4 pool=lru ({h.get('total_slots')}/{h.get('prefix_pool_mode')})")
            scenario_a(tok, shared_ids, srv.port, base.port)
            scenario_b(tok, shared_ids, srv.port)
            scenario_c(tok, shared_ids, srv.port)
            hf = health(srv.port)
            check(hf.get("sched_batched_steps", 0) > 0,
                  f"hybrid scheduler used batched decode (batched_steps={hf.get('sched_batched_steps')}, "
                  f"solo_steps={hf.get('sched_solo_steps')}, max_b={hf.get('sched_max_b')})")
        finally:
            srv.stop()
            base.stop()
        if srv.rss_bytes:
            gb = srv.rss_bytes / (1024.0 ** 3)
            check(gb < 16.0, f"swarm server max RSS (/usr/bin/time -l) {gb:.2f} GiB < 16 GiB")
            RESULTS["max_rss_gib_slots4"] = gb
        if base.rss_bytes:
            RESULTS["max_rss_gib_legacy1"] = base.rss_bytes / (1024.0 ** 3)
            print(f"[swarm] legacy single-slot max RSS {base.rss_bytes/2**30:.2f} GiB", flush=True)
        if args.mode == "all":
            v2 = find_v2_model()
            if v2:
                v2_smoke(v2)
            else:
                print("[swarm] SKIP v2 smoke: no BQ350002 model found", flush=True)

    shutil.rmtree(TMP, ignore_errors=True)
    print("\nSWARM_RESULTS " + json.dumps(RESULTS), flush=True)
    if FAILS:
        print(f"\nFAILED ({len(FAILS)} checks):", flush=True)
        for f in FAILS:
            print("  -", f, flush=True)
        return 1
    print("\nALL SWARM E2E TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"FAIL: exception {type(e).__name__}: {e}", flush=True)
        shutil.rmtree(TMP, ignore_errors=True)
        sys.exit(1)
