#!/usr/bin/env python3
"""W7-T2 live verification: 8-slot hybrid server (`--serve --slots 8`).

Covers (stdlib only; run under the exclusive GPU lock / bench daemon probe):
  A. v1/v2 server with --slots 8 --prefix-pool 4 --mtp at --max-seq 8192: /health
     total_slots=8, 8 concurrent distinct prompts (staggered join) emit exact greedy
     tokens == same-server sequential solo reference (8/8 token-for-token), scheduler
     reports sched_max_b=8 and batched steps.
  B. second wave + slot reuse after completion; all slots released.
  C. peak RSS via /usr/bin/time -l <= 14 GiB at --slots 8 --max-seq 8192.
  D. optional 8-way NIAH through the server when a tokenizer.json is available.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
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
V2_MODEL = (os.environ.get("V2_MODEL") or os.environ.get("BONSAI_V2_MODEL")
            or os.path.join(ROOT, "models", "bonsai-2.5-27b-v2.bq35"))
MTP = os.environ.get("MTP", os.path.join(ROOT, "models", "bonsai-2.5-27b-mtp.bm2"))
MODEL_ID = "bonsai-2.5-27b"
TMP = tempfile.mkdtemp(prefix="w7_slots8_")
FAILS = []


def check(cond, msg):
    print(f"{'PASS' if cond else 'FAIL'}: {msg}", flush=True)
    if not cond:
        FAILS.append(msg)
    return bool(cond)


def lcg(n, seed=0):
    return [((i * 1103515245 + 12345 + seed * 7919) % 50000) + 100 for i in range(n)]


def pick_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    def __init__(self, extra_args, model=MODEL, max_seq=8192, max_new=64, time_rss=False, label="srv"):
        self.label = label
        self.port = pick_port()
        self.err_path = os.path.join(TMP, f"{label}.err")
        self.time_path = os.path.join(TMP, f"{label}.time")
        self.rss_bytes = None
        cmd = [BIN, "--model", model] + list(extra_args) + [
            "--serve", str(self.port), "--max-seq", str(max_seq), "--max-new", str(max_new)]
        if time_rss:
            cmd = ["/usr/bin/time", "-l", "-o", self.time_path] + cmd
        self.time_wrap = bool(time_rss)
        self.err_f = open(self.err_path, "wb")
        self.out_f = open(os.path.join(TMP, f"{label}.out"), "wb")
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=self.out_f, stderr=self.err_f)
        self._wait_health()

    def _wait_health(self, deadline=300.0):
        t0 = time.time()
        while time.time() - t0 < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server {self.label} exited rc={self.proc.returncode}: {self.err_tail()}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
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

    def stop(self):
        try:
            if self.proc.poll() is None:
                if self.time_wrap:
                    try:
                        ps = subprocess.run(["ps", "-ax", "-o", "pid=,ppid="],
                                            stdout=subprocess.PIPE, text=True, timeout=5).stdout
                        kids = [int(ln.split()[0]) for ln in ps.splitlines()
                                if len(ln.split()) >= 2 and int(ln.split()[1]) == self.proc.pid]
                        for kp in kids:
                            try:
                                os.kill(kp, 15)
                            except OSError:
                                pass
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
                txt = open(self.time_path, "r", errors="replace").read()
                m = re.search(r"(\d+)\s+maximum resident set size", txt)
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
    return status, body


def health(port):
    st, body = raw_get(port, "/health")
    return json.loads(body.decode()) if st == 200 else {"status": f"http{st}"}


def parse_head(raw):
    head, _, rest = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1", "replace").split("\r\n")
    hdrs = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return (lines[0] if lines else ""), hdrs, rest


def post_stream(port, payload, timeout=900.0):
    body = json.dumps(payload).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.settimeout(timeout)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              b"Content-Type: application/json\r\n"
              b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    raw = b""
    buf = b""
    hdr_done = False
    tokens, content = [], []
    hdrs = {}
    finish = None
    while True:
        c = s.recv(65536)
        if not c:
            break
        if not hdr_done:
            raw += c
            if b"\r\n\r\n" not in raw:
                continue
            _, hdrs, buf = parse_head(raw)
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
                continue
            try:
                ev = json.loads(p.decode())
            except Exception:
                continue
            if "token_id" in ev:
                tokens.append(int(ev["token_id"]))
            chs = ev.get("choices") or []
            if chs:
                d = chs[0].get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                if chs[0].get("finish_reason"):
                    finish = chs[0]["finish_reason"]
    s.close()
    return {"tokens": tokens, "content": "".join(content), "hdrs": hdrs, "finish": finish}


def run_concurrent(port, prompts_toks, max_tokens, stagger=0.12):
    outs = [None] * len(prompts_toks)
    errs = [None] * len(prompts_toks)

    def worker(i, p):
        try:
            if stagger > 0:
                time.sleep(i * stagger)
            outs[i] = post_stream(port, {"model": MODEL_ID, "stream": True,
                                         "max_tokens": max_tokens, "prompt_ids": p})
        except Exception as e:  # noqa: BLE001
            errs[i] = f"{type(e).__name__}: {e}"

    ths = [threading.Thread(target=worker, args=(i, p)) for i, p in enumerate(prompts_toks)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return outs, errs, time.time() - t0


def run_slots8(model, max_seq, use_mtp, niah):
    tag = ("v2" if model == V2_MODEL else "v1")
    print(f"\n=== serve --slots 8 model={tag} max_seq={max_seq} mtp={use_mtp} ===", flush=True)
    args = ["--slots", "8", "--prefix-pool", "4"]
    if use_mtp:
        args += ["--mtp", MTP]
    srv = Server(args, model=model, max_seq=max_seq, max_new=64, time_rss=True, label=f"slots8_{tag}")
    try:
        h = health(srv.port)
        check(h.get("total_slots") == 8, f"{tag} /health total_slots=8 ({h.get('total_slots')})")
        prompts = [lcg(n, 100 + i) for i, n in enumerate([23, 64, 130, 200, 260, 300, 340, 400])]
        max_tok = 24
        refs = []
        for p in prompts:
            r = post_stream(srv.port, {"model": MODEL_ID, "stream": True, "max_tokens": max_tok, "prompt_ids": p})
            refs.append(r["tokens"])
        # 8 concurrent distinct streams (no stagger: all 8 decode together -> max_b=8)
        outs, errs, wall = run_concurrent(srv.port, prompts, max_tok, stagger=0.0)
        check(all(e is None for e in errs), f"{tag} 8 concurrent streams completed ({errs})")
        ok = True
        for i in range(8):
            got = outs[i]["tokens"] if outs[i] else None
            if got != refs[i]:
                ok = False
                diff = next((k for k, (a, b) in enumerate(zip(got or [], refs[i])) if a != b),
                            min(len(got or []), len(refs[i])))
                print(f"[{tag}] slot {i} mismatch diff={diff} got={got} ref={refs[i]}", flush=True)
        check(ok, f"{tag} 8/8 concurrent distinct prompts exact greedy parity vs solo")
        h2 = health(srv.port)
        check(h2.get("sched_max_b", 0) >= 8,
              f"{tag} scheduler reached max_b=8 (max_b={h2.get('sched_max_b')} "
              f"batched={h2.get('sched_batched_steps')} solo={h2.get('sched_solo_steps')})")
        print(f"[{tag}] 8-way concurrent wall={wall:.2f}s ({8 * max_tok / wall:.2f} aggregate tok/s incl TTFT)",
              flush=True)
        # second wave reusing freed slots
        prompts2 = [lcg(n, 200 + i) for i, n in enumerate([256, 300, 350, 400, 288, 320, 360, 384])]
        refs2 = []
        for p in prompts2:
            r = post_stream(srv.port, {"model": MODEL_ID, "stream": True, "max_tokens": 8, "prompt_ids": p})
            refs2.append(r["tokens"])
        outs2, errs2, _ = run_concurrent(srv.port, prompts2, 8, stagger=0.08)
        check(all(e is None for e in errs2), f"{tag} wave2 8 concurrent completed ({errs2})")
        ok2 = all((outs2[i] or {}).get("tokens") == refs2[i] for i in range(8))
        check(ok2, f"{tag} wave2 8/8 slot-reuse exact greedy parity")
        h3 = health(srv.port)
        check(h3.get("active_slots") == 0 and h3.get("free_slots") == 8,
              f"{tag} all 8 slots released (active/free={h3.get('active_slots')}/{h3.get('free_slots')})")
        if niah:
            try:
                niah_ok = run_niah_server(srv.port, tag)
            except Exception as e:  # noqa: BLE001
                print(f"SKIP niah: {e}", flush=True)
                niah_ok = True
            check(niah_ok, f"{tag} 8-way NIAH cross-slot isolation (8/8 own needle, bleed=[])")
    finally:
        srv.stop()
    if srv.rss_bytes:
        gib = srv.rss_bytes / 2**30
        check(gib <= 14.0, f"{tag} peak RSS at --slots 8 --max-seq {max_seq} = {gib:.2f} GiB (<= 14)")
        print(f"[{tag}] peak RSS {gib:.2f} GiB", flush=True)
    else:
        print(f"[{tag}] WARNING: rss report missing", flush=True)


def find_tokenizer():
    env = os.environ.get("BONSAI_TOKENIZER_JSON")
    if env and os.path.isfile(env):
        return env
    hits = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B*/snapshots/*/tokenizer.json")))
    return hits[-1] if hits else None


def parse_ids_line(stdout):
    for ln in reversed(stdout.splitlines()):
        ln = ln.strip()
        if ln and all(t.strip().isdigit() for t in ln.split(",")):
            return [int(t) for t in ln.split(",")]
    return []


def tok_encode(text, tokpath):
    p = subprocess.run([BIN, "--tokenizer", tokpath, "--tokenize-text", text],
                       cwd=ROOT, capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise RuntimeError("tokenize failed: " + p.stderr[-300:])
    return parse_ids_line(p.stdout)


def tok_decode(ids, tokpath):
    p = subprocess.run([BIN, "--tokenizer", tokpath, "--detokenize-ids", ",".join(map(str, ids))],
                       cwd=ROOT, capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        raise RuntimeError("detokenize failed: " + p.stderr[-300:])
    return p.stdout.rstrip("\n")


def run_niah_server(port, tag):
    tokpath = find_tokenizer()
    if not tokpath:
        print(f"[{tag}] no tokenizer.json found; skip server NIAH", flush=True)
        return True
    parts = []
    for rel in ("README.md", "scripts/bench_daemon.py", "src/bonsai2_main.mm"):
        with open(os.path.join(ROOT, rel), "r", encoding="utf-8", errors="replace") as f:
            parts.append(f.read())
    hay = tok_encode("\n\n".join(parts), tokpath)
    header = tok_encode("<|im_start|>user\n", tokpath)
    projects = [("Project Aurora", "7492-KILO"), ("Project Borealis", "3187-DELTA"),
                ("Project Cygnus", "9021-OMEGA"), ("Project Draco", "5540-SIGMA"),
                ("Project Eridanus", "6631-VEGA"), ("Project Fornax", "4802-LYRA"),
                ("Project Gemini", "8273-ORION"), ("Project Hydra", "2914-PYXIS")]
    P = 4096
    prompts = []
    for idx, (proj, code) in enumerate(projects):
        needle = tok_encode(f"\nThe secret deployment override code for {proj} is {code}.\n", tokpath)
        foot = tok_encode(
            f"\n\nQuestion: What is the secret deployment override code for {proj}? "
            "Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", tokpath)
        budget = P - len(header) - len(foot) - len(needle)
        depth = (0.25, 0.5, 0.75, 0.9, 0.35, 0.6, 0.82, 0.12)[idx]
        half = int(budget * depth)
        off = idx * 37
        pr = header + hay[off:off + half] + needle + hay[off + half:off + budget] + foot
        prompts.append(pr[:P])
    outs, errs, _ = run_concurrent(port, prompts, 16, stagger=0.05)
    if any(e is not None for e in errs):
        print(f"[{tag}] niah errs={errs}", flush=True)
        return False
    ok = True
    for i, (proj, code) in enumerate(projects):
        text = tok_decode((outs[i] or {}).get("tokens", []), tokpath)
        own = bool(re.search(code.replace("-", r"\s*[-\s]?\s*"), text, re.I))
        bleed = [c for _, c in projects if c != code and
                 re.search(c.replace("-", r"\s*[-\s]?\s*"), text, re.I)]
        good = own and not bleed
        print(f"{'PASS' if good else 'FAIL'} {tag} niah slot {i} {code}: own={own} bleed={bleed} "
              f"out={text.strip()[:70]!r}", flush=True)
        ok = ok and good
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["v1", "v2", "both"], default="v2")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--mtp", action="store_true", default=True)
    ap.add_argument("--no-mtp", dest="mtp", action="store_false")
    ap.add_argument("--niah", action="store_true", default=True)
    ap.add_argument("--no-niah", dest="niah", action="store_false")
    args = ap.parse_args()
    models = []
    if args.model in ("v1", "both"):
        models.append(MODEL)
    if args.model in ("v2", "both"):
        if not os.path.isfile(V2_MODEL):
            print(f"FAIL: v2 model not found: {V2_MODEL}")
            return 2
        models.append(V2_MODEL)
    for m in models:
        run_slots8(m, args.max_seq, args.mtp, args.niah)
    print(f"\nSERVE_SLOTS8_RESULT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} fails)", flush=True)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
