#!/usr/bin/env python3
"""W6 track 1 live verification: multi-slot pool + forkable prefix cache + non-blocking HTTP.

Covers (stdlib only; starts/stops model servers under probe GPU ownership):
  A. CLI validation (--slots range, --prefix-pool, require --serve), /health + /v1/models fields.
  B. 4 concurrent SSE clients with distinct prompts on v1 (incl. >256-token sliced prefills):
     slot isolation (each output == sequential B=1 greedy), /health active/free slots,
     concurrent stream not blocked by another slot's long prefill.
  C. Client disconnect mid-stream -> immediate cancel + slot release (no leaked slot).
  D. Shared in-RAM LRU prefix pool fork: prime common prefix, 4 concurrent agents fork it
     (X-Prefix-Reused: 1, bit-exact vs full-prefill baseline, hit rate/size increments,
     shared prefix not evicted), exact-match reuse (suffix 0) fast TTFT, LRU capacity bound.
  E. --serve --mtp with 4 slots + pool: concurrent forks/exact match == legacy MTP server tokens.
  F. --serve --tokenizer with --slots 4 + pool (if tokenizer.json available): messages exact reuse.
  G. v2 (BQ350002) 4 concurrent SSE slot isolation + pool fork parity (if v2 model available).
  H. --slots 4 at --max-seq 16384: full 16K prefill max RSS measured with /usr/bin/time -l.
"""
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

FAILS = []
TMP = tempfile.mkdtemp(prefix="w6_multislot_")


def check(cond, msg):
    if cond:
        print(f"PASS: {msg}", flush=True)
    else:
        print(f"FAIL: {msg}", flush=True)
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
    def __init__(self, extra_args, model=MODEL, max_seq=2048, max_new=32, env_extra=None, label="srv", time_rss=False):
        self.label = label
        self.port = pick_port()
        self.err_path = os.path.join(TMP, f"{label}.err")
        self.time_path = os.path.join(TMP, f"{label}.time")
        self.rss_bytes = None
        cmd = [BIN, "--model", model] + list(extra_args) + [
            "--serve", str(self.port), "--max-seq", str(max_seq), "--max-new", str(max_new)]
        if time_rss:
            cmd = ["/usr/bin/time", "-l", "-o", self.time_path] + cmd
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        self.err_f = open(self.err_path, "wb")
        self.out_f = open(os.path.join(TMP, f"{label}.out"), "wb")
        self.time_wrap = bool(time_rss)
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=self.out_f, stderr=self.err_f)
        self._wait_health()

    def _wait_health(self, deadline=240.0):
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
        t = self.err_text()
        return t[-n:]

    def rss_kb(self):
        try:
            p = subprocess.run(["ps", "-o", "rss=", "-p", str(self.proc.pid)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5)
            return int(p.stdout.strip().splitlines()[0].strip())
        except Exception:
            return None

    def stop(self):
        try:
            if self.proc.poll() is None:
                if getattr(self, "time_wrap", False):
                    # /usr/bin/time does not forward SIGTERM: signal the server child so time
                    # exits normally and writes its -l report (max RSS), then wait for it.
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
    hdrs = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status, hdrs, body


def health(port):
    st, _, body = raw_get(port, "/health")
    return json.loads(body.decode()) if st == 200 else {"status": f"http{st}"}


def post_raw(port, payload, timeout=300.0):
    body = json.dumps(payload).encode()
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.settimeout(timeout)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              b"Content-Type: application/json\r\n"
              b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    return s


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


def json_request(port, payload, timeout=300.0):
    s = post_raw(port, payload, timeout)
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


def sse_request(port, payload, timeout=300.0, abort_after=None, on_event=None):
    s = post_raw(port, payload, timeout)
    t_send = time.perf_counter()
    raw = b""
    buf = b""
    hdr_done = False
    status_line = ""
    hdrs = {}
    tokens, content_tokens, tok_times = [], [], []
    role_seen = done_seen = False
    finish = None
    usage = None
    prefix_body = None
    t_first = None
    t_end = None
    aborted = False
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
            if on_event:
                on_event(ev, now)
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
                content_tokens.append(delta["content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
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
    return {"status_line": status_line, "hdrs": hdrs, "tokens": tokens, "content_tokens": content_tokens,
            "tok_times": tok_times, "t_first": t_first, "t_end": t_end - t_send, "role_seen": role_seen,
            "done_seen": done_seen, "finish": finish, "usage": usage, "prefix_body": prefix_body}


def sse_payload(prompt_ids, max_tokens, include_usage=False, extra=None):
    p = {"model": MODEL_ID, "stream": True, "max_tokens": max_tokens, "prompt_ids": prompt_ids}
    if include_usage:
        p["stream_options"] = {"include_usage": True}
    if extra:
        p.update(extra)
    return p


def json_payload(prompt_ids, max_tokens, extra=None):
    p = {"model": MODEL_ID, "stream": False, "max_tokens": max_tokens, "prompt_ids": prompt_ids}
    if extra:
        p.update(extra)
    return p


def run_pool(port, payloads, timeout=300.0):
    n = len(payloads)
    outs = [None] * n
    errs = [None] * n
    barrier = threading.Barrier(n)

    def worker(i):
        try:
            barrier.wait(timeout=30)
            outs[i] = sse_request(port, payloads[i], timeout=timeout)
        except Exception as e:
            errs[i] = repr(e)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in ths:
        t.start()
    return ths, outs, errs


def create_v2_path():
    cands = []
    if os.environ.get("V2_MODEL"):
        cands.append(os.environ["V2_MODEL"])
    parent = os.path.dirname(ROOT)
    cands += [
        os.path.join(parent, "w3_base243", "w3_v2_model.bq35"),
        os.path.join(ROOT, "models", "w3_v2_model.bq35"),
        os.path.join(ROOT, "models", "bonsai-2.5-27b-v2.bq35"),
    ]
    cands += sorted(glob.glob(os.path.join(parent, "*", "*v2*.bq35")))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def find_tokenizer():
    if os.environ.get("TOKENIZER"):
        return os.environ["TOKENIZER"] if os.path.isfile(os.environ["TOKENIZER"]) else None
    pats = [
        os.path.expanduser("~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B*/snapshots/*/tokenizer.json"),
        os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-*/snapshots/*/tokenizer.json"),
    ]
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None


def cli_expect_reject(extra, pat):
    try:
        p = subprocess.run([BIN, "--model", MODEL] + extra, cwd=ROOT, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    err = (p.stderr or "") + (p.stdout or "")
    ok = p.returncode != 0 and re.search(pat, err) is not None
    return ok, err.strip().splitlines()[-1][:160] if err.strip() else ""


def main():
    if not os.path.isfile(MODEL):
        print(f"FAIL: missing model {MODEL}")
        return 1
    print(f"[w6] worktree={ROOT} model={MODEL}", flush=True)

    # =====================================================================
    # A. CLI validation + /health + /v1/models fields
    # =====================================================================
    port_dummy = pick_port()
    ok, msg = cli_expect_reject(["--serve", str(port_dummy), "--slots", "9", "--max-seq", "256"], r"--slots")
    check(ok, f"CLI rejects --slots 9 pre-load ({msg})")
    ok, msg = cli_expect_reject(["--serve", str(port_dummy), "--slots", "0", "--max-seq", "256"], r"--slots")
    check(ok, f"CLI rejects --slots 0 pre-load ({msg})")
    ok, msg = cli_expect_reject(["--slots", "4"], r"--serve")
    check(ok, f"CLI rejects --slots without --serve ({msg})")
    ok, msg = cli_expect_reject(["--serve", str(port_dummy), "--slots", "4", "--bind", "0.0.0.0",
                                 "--max-seq", "256"], r"loopback|Refusing")
    check(ok, f"CLI still rejects non-loopback bind with --slots ({msg})")

    # =====================================================================
    # B/C. v1 slot isolation + concurrency + prefill interleave + disconnect
    # =====================================================================
    srv = Server(["--slots", "4", "--prefix-pool", "0"], label="v1_iso")
    try:
        h = health(srv.port)
        check(h.get("status") == "ok" and h.get("model") == MODEL_ID and h.get("model_id") == MODEL_ID,
              f"/health keeps status/model/model_id fields ({h.get('status')},{h.get('model')})")
        check(h.get("model_format") == "BQ350001", f"/health model_format=BQ350001 (got {h.get('model_format')})")
        check(h.get("total_slots") == 4 and h.get("active_slots") == 0 and h.get("free_slots") == 4,
              f"/health slots total/active/free = 4/0/4 (got {h.get('total_slots')}/{h.get('active_slots')}/{h.get('free_slots')})")
        for k in ("prefix_cache_hits", "prefix_cache_misses", "prefix_cache_size", "prefix_cache_hit_rate",
                  "prefix_cache_capacity"):
            check(k in h, f"/health has {k}")
        check(h.get("prefix_cache_capacity") == 0 and h.get("prefix_pool_mode") == "off",
              f"--prefix-pool 0 disables cache (cap={h.get('prefix_cache_capacity')}, mode={h.get('prefix_pool_mode')})")
        st, _, body = raw_get(srv.port, "/v1/models")
        md = json.loads(body.decode())
        ids = [m.get("id") for m in md.get("data", [])]
        check(st == 200 and md.get("object") == "list" and MODEL_ID in ids, "/v1/models lists model")
        m0 = md["data"][0]
        check(m0.get("model_format") == "BQ350001" and m0.get("slots") == 4,
              f"/v1/models model has model_format/slots ({m0.get('model_format')}/{m0.get('slots')})")

        prompts = [lcg(300, 1), lcg(400, 2), lcg(512, 3), lcg(600, 4)]
        refs = []
        for p in prompts:
            r = json_request(srv.port, json_payload(p, 12))
            check(r["status_line"].startswith("HTTP/1.1 200"), f"sequential baseline HTTP 200 (len={len(p)})")
            refs.append(r["json"]["token_ids"])

        # concurrent 4 SSE with health polling
        poll_stop = threading.Event()
        poll_stats = {"max_active": 0, "min_free": 99, "max_latency": 0.0, "samples": 0}

        def poller():
            while not poll_stop.is_set():
                t0 = time.perf_counter()
                try:
                    hh = health(srv.port)
                    dt = time.perf_counter() - t0
                    poll_stats["max_latency"] = max(poll_stats["max_latency"], dt)
                    poll_stats["samples"] += 1
                    if isinstance(hh.get("active_slots"), int):
                        poll_stats["max_active"] = max(poll_stats["max_active"], hh["active_slots"])
                        poll_stats["min_free"] = min(poll_stats["min_free"], hh["free_slots"])
                except Exception:
                    pass
                time.sleep(0.01)

        pt = threading.Thread(target=poller)
        pt.start()
        payloads = [sse_payload(p, 12) for p in prompts]
        ths, outs, errs = run_pool(srv.port, payloads)
        for t in ths:
            t.join()
        poll_stop.set()
        pt.join()
        check(all(e is None for e in errs), f"4 concurrent SSE completed without transport errors ({errs})")
        for i in range(4):
            r = outs[i]
            ok = (r is not None and r["status_line"].startswith("HTTP/1.1 200") and r["tokens"] == refs[i]
                  and r["role_seen"] and r["done_seen"] and r["finish"] == "length"
                  and r["hdrs"].get("x-prefix-reused") == "0")
            check(ok, f"v1 slot {i} (len={len(prompts[i])}) concurrent SSE == sequential B=1 greedy ({len(refs[i])} tok)")
            if not ok and r is not None:
                print("   ref:", refs[i], "\n   got:", r["tokens"], flush=True)
        check(poll_stats["max_active"] == 4 and poll_stats["min_free"] == 0,
              f"/health observed all 4 slots busy during concurrent streams (max_active={poll_stats['max_active']}, min_free={poll_stats['min_free']})")
        check(poll_stats["max_latency"] < 1.0,
              f"/health responsive while 4 slots busy (max {poll_stats['max_latency']*1e3:.1f}ms)")
        h = health(srv.port)
        check(h.get("active_slots") == 0 and h.get("free_slots") == 4, "all slots released after concurrent streams")

        # concurrent stream not blocked by another slot's long prefill
        short_prompt = lcg(32, 9)
        short_ref = json_request(srv.port, json_payload(short_prompt, 12))["json"]["token_ids"]
        long_prompt = lcg(1024, 5)
        res = {}

        def do_long():
            res["long"] = sse_request(srv.port, sse_payload(long_prompt, 2))

        def do_short():
            res["short"] = sse_request(srv.port, sse_payload(short_prompt, 12))

        tl = threading.Thread(target=do_long)
        tl.start()
        time.sleep(0.15)
        ts = threading.Thread(target=do_short)
        ts.start()
        tl.join()
        ts.join()
        check(res["short"]["tokens"] == short_ref, "short stream parity during long prefill")
        check(res["short"]["t_first"] is not None and res["long"]["t_first"] is not None and
              res["short"]["t_first"] < res["long"]["t_first"],
              f"short stream first token ({res['short']['t_first']*1e3:.0f}ms) arrives before long prefill completes ({res['long']['t_first']*1e3:.0f}ms)")

        # client disconnect mid-stream frees slot immediately
        r = sse_request(srv.port, sse_payload([760, 6511, 314, 9338, 369], 256), abort_after=1)
        t0 = time.time()
        released = False
        while time.time() - t0 < 3.0:
            hh = health(srv.port)
            if hh.get("active_slots") == 0 and hh.get("free_slots") == 4:
                released = True
                break
            time.sleep(0.05)
        release_ms = (time.time() - t0) * 1e3
        check(released, f"client disconnect mid-stream releases slot within {release_ms:.0f}ms")
        disc_log = False
        for _ in range(30):
            if "client_disconnected=1" in srv.err_text():
                disc_log = True
                break
            time.sleep(0.05)
        check(disc_log, "server log records client_disconnected=1 for aborted stream")
        r = json_request(srv.port, json_payload([760, 6511, 314, 9338, 369], 4))
        check(r["status_line"].startswith("HTTP/1.1 200") and len(r["json"]["token_ids"]) == 4,
              "server still serves requests after disconnect")
        check(health(srv.port).get("active_slots") == 0, "no leaked slot after disconnect + follow-up request")
    finally:
        srv.stop()

    # =====================================================================
    # D. v1 shared prefix pool: 4 concurrent forks + exact match + LRU bound
    # =====================================================================
    P = lcg(512, 0)
    sufs = [lcg(16, 10 + i) for i in range(4)]
    Bs = [P + s for s in sufs]
    Q = P + lcg(8, 77)
    base_payloads = [C for C in ([P, Q] + Bs)]

    ref_srv = Server(["--slots", "4", "--prefix-pool", "0"], label="v1_ref")
    try:
        refP = json_request(ref_srv.port, json_payload(P, 8))["json"]["token_ids"]
        refQ = json_request(ref_srv.port, json_payload(Q, 8))["json"]["token_ids"]
        refBs = [json_request(ref_srv.port, json_payload(B, 8))["json"]["token_ids"] for B in Bs]
    finally:
        ref_srv.stop()

    pool_srv = Server(["--slots", "4"], label="v1_pool")
    try:
        h0 = health(pool_srv.port)
        check(h0.get("prefix_pool_mode") == "lru" and h0.get("prefix_cache_capacity") == 4,
              f"--slots 4 default prefix pool lru cap 4 (mode={h0.get('prefix_pool_mode')}, cap={h0.get('prefix_cache_capacity')})")
        prime = json_request(pool_srv.port, json_payload(P, 1))
        check(prime["status_line"].startswith("HTTP/1.1 200") and
              prime["hdrs"].get("x-prefix-reused") == "0" and prime["json"].get("prefix_reused") is False,
              "prime common prefix: full prefill, X-Prefix-Reused: 0")
        h1 = health(pool_srv.port)
        check(h1.get("prefix_cache_size") >= 1 and h1.get("prefix_cache_misses") == 1 and h1.get("prefix_cache_hits") == 0,
              f"prime records miss + pool entry (size={h1.get('prefix_cache_size')}, hits={h1.get('prefix_cache_hits')}, misses={h1.get('prefix_cache_misses')})")

        payloads = [sse_payload(B, 8, include_usage=(i == 0)) for i, B in enumerate(Bs)]
        ths, outs, errs = run_pool(pool_srv.port, payloads)
        for t in ths:
            t.join()
        check(all(e is None for e in errs), f"4 concurrent prefix forks completed ({errs})")
        for i in range(4):
            r = outs[i]
            ok = (r is not None and r["status_line"].startswith("HTTP/1.1 200")
                  and r["hdrs"].get("x-prefix-reused") == "1" and r["prefix_body"] is True
                  and r["tokens"] == refBs[i] and r["role_seen"] and r["done_seen"] and r["finish"] == "length")
            check(ok, f"fork {i}: X-Prefix-Reused 1, SSE tokens == full-prefill baseline ({len(refBs[i])} tok)")
            if not ok and r is not None:
                print("   ref:", refBs[i], "\n   got:", r["tokens"], flush=True)
        check(outs[0] is not None and isinstance(outs[0]["usage"], dict) and
              outs[0]["usage"].get("prompt_tokens") == len(Bs[0]) and
              outs[0]["usage"].get("completion_tokens") == len(refBs[0]),
              "fork stream usage chunk counts correct")
        h2 = health(pool_srv.port)
        check(h2.get("prefix_cache_hits") == 4 and h2.get("prefix_cache_misses") == 1,
              f"pool hit/miss counters after 4 forks: hits={h2.get('prefix_cache_hits')} misses={h2.get('prefix_cache_misses')}")
        check(abs(h2.get("prefix_cache_hit_rate", 0) - 0.8) < 1e-6,
              f"prefix_cache_hit_rate = 0.8 after 4 hits/1 miss (got {h2.get('prefix_cache_hit_rate')})")
        check(1 <= h2.get("prefix_cache_size", 0) <= 4 and h2.get("prefix_cache_bytes", 0) > 0,
              f"pool size bounded <= capacity (size={h2.get('prefix_cache_size')}, bytes={h2.get('prefix_cache_bytes')})")
        for i, r in enumerate(outs):
            if r:
                print(f"[w6] concurrent fork {i}: client_ttft={r['t_first']*1e3:.1f}ms", flush=True)

        # single fresh forked request TTFT vs prime full prefill
        Bnew = P + lcg(8, 99)
        single_ref_srv = Server(["--slots", "4", "--prefix-pool", "0"], label="v1_ref2")
        try:
            refBnew = json_request(single_ref_srv.port, json_payload(Bnew, 4))["json"]["token_ids"]
        finally:
            single_ref_srv.stop()
        prime_full_ms = None
        m = re.search(r"\[serve\] req#1 .*? ttft=([0-9.]+)ms", pool_srv.err_text())
        if m:
            prime_full_ms = float(m.group(1))
        single = sse_request(pool_srv.port, sse_payload(Bnew, 4))
        check(single["tokens"] == refBnew and single["hdrs"].get("x-prefix-reused") == "1",
              "single forked request parity + reuse")
        if prime_full_ms is not None and single["t_first"] is not None:
            check(single["t_first"] * 1e3 < 0.5 * prime_full_ms,
                  f"fork TTFT {single['t_first']*1e3:.1f}ms < 0.5x full prefill {prime_full_ms:.1f}ms")

        # exact-match fork (suffix 0): shared prefix P still resident (not evicted by agents)
        exP = sse_request(pool_srv.port, sse_payload(P, 8))
        check(exP["hdrs"].get("x-prefix-reused") == "1" and exP["tokens"] == refP and exP["finish"] == "length",
              "exact-match reuse of shared prefix P (suffix 0) parity")
        check(exP["t_first"] is not None and exP["t_first"] * 1e3 < 100.0,
              f"exact-match fork TTFT {exP['t_first']*1e3:.1f}ms (ms-scale)")
        # exact-match of a saved full prompt Q
        saveQ = json_request(pool_srv.port, json_payload(Q, 1))
        exQ = sse_request(pool_srv.port, sse_payload(Q, 8))
        check(exQ["hdrs"].get("x-prefix-reused") == "1" and exQ["tokens"] == refQ,
              "exact-match reuse of saved extension prompt Q parity")
        h3 = health(pool_srv.port)
        check(h3.get("prefix_cache_hits", 0) > h2.get("prefix_cache_hits", 0),
              f"hit count increments on exact-match reuse ({h2.get('prefix_cache_hits')} -> {h3.get('prefix_cache_hits')})")
        # LRU capacity bound under churn
        for k in range(6):
            r = json_request(pool_srv.port, json_payload(lcg(64, 200 + k), 1))
            check_status = r["status_line"].startswith("HTTP/1.1 200")
        h4 = health(pool_srv.port)
        check(h4.get("prefix_cache_size", 99) <= 4,
              f"pool size stays <= capacity after churn (size={h4.get('prefix_cache_size')})")
    finally:
        pool_srv.stop()

    # =====================================================================
    # E. --serve --mtp with 4 slots + pool
    # =====================================================================
    if os.path.isfile(MTP):
        P_m = lcg(256, 0)
        Bs_m = [P_m + lcg(12, 10 + i) for i in range(4)]
        leg = Server(["--mtp", MTP], label="mtp_leg")
        try:
            refPm = json_request(leg.port, json_payload(P_m, 8))["json"]["token_ids"]
            refBsm = [json_request(leg.port, json_payload(B, 8))["json"]["token_ids"] for B in Bs_m]
            check("MTP speculative decode ENABLED" in leg.err_text(), "legacy MTP server reference ready")
        finally:
            leg.stop()
        mpool = Server(["--mtp", MTP, "--slots", "4"], label="mtp_pool")
        try:
            pr = json_request(mpool.port, json_payload(P_m, 1))
            check(pr["hdrs"].get("x-prefix-reused") == "0", "MTP pool prime common prefix reuse=0")
            payloads = [sse_payload(B, 8) for B in Bs_m]
            ths, outs, errs = run_pool(mpool.port, payloads)
            for t in ths:
                t.join()
            check(all(e is None for e in errs), f"MTP concurrent forks completed ({errs})")
            for i in range(4):
                r = outs[i]
                ok = (r is not None and r["status_line"].startswith("HTTP/1.1 200")
                      and r["hdrs"].get("x-prefix-reused") == "1" and r["tokens"] == refBsm[i]
                      and r["finish"] == "length" and r["done_seen"])
                check(ok, f"MTP fork {i}: reuse=1, tokens == legacy --serve --mtp baseline ({len(refBsm[i])} tok)")
                if not ok and r is not None:
                    print("   ref:", refBsm[i], "\n   got:", r["tokens"], flush=True)
            exPm = sse_request(mpool.port, sse_payload(P_m, 8))
            check(exPm["hdrs"].get("x-prefix-reused") == "1" and exPm["tokens"] == refPm and exPm["finish"] == "length",
                  "MTP exact-match prefix reuse parity")
            check("mtp_rounds=" in mpool.err_text(), "MTP pool server logs mtp_rounds stats")
            hm = health(mpool.port)
            check(hm.get("prefix_cache_hits", 0) >= 5, f"MTP pool hit count incremented ({hm.get('prefix_cache_hits')})")
        finally:
            mpool.stop()
    else:
        print(f"[w6] SKIP MTP phase: missing {MTP}")

    # =====================================================================
    # F. tokenizer + pool + slots 4 (if tokenizer available)
    # =====================================================================
    tok_path = find_tokenizer()
    if tok_path and os.path.isfile(tok_path):
        tok_args = ["--slots", "4", "--tokenizer", tok_path]
        if os.path.isfile(MTP):
            tok_args = ["--mtp", MTP] + tok_args
        tsrv = Server(tok_args, label="tok_pool", max_new=16)
        try:
            msg_req_ns = {"model": MODEL_ID, "stream": False, "max_tokens": 8,
                          "messages": [{"role": "system", "content": "You are brief."},
                                       {"role": "user", "content": "Hello world"}]}
            r1 = json_request(tsrv.port, msg_req_ns)
            d1 = r1["json"]
            ids1 = d1.get("token_ids", [])
            content1 = d1["choices"][0]["message"]["content"]
            check(r1["status_line"].startswith("HTTP/1.1 200") and len(ids1) >= 1 and
                  content1 != ",".join(map(str, ids1)),
                  "tokenizer+pool+mtp+slots4 messages non-stream decoded text")
            msg_req_s = dict(msg_req_ns)
            msg_req_s["stream"] = True
            r2 = sse_request(tsrv.port, msg_req_s)
            check(r2["status_line"].startswith("HTTP/1.1 200") and r2["tokens"] == ids1 and
                  "".join(r2["content_tokens"]) == content1,
                  "tokenizer+pool exact-match SSE messages parity with non-stream")
            check(r2["hdrs"].get("x-prefix-reused") == "1", "tokenizer+pool exact-match second request reuse=1")
            h = health(tsrv.port)
            check(h.get("prefix_cache_hits", 0) >= 1, f"tokenizer+pool hit counter incremented ({h.get('prefix_cache_hits')})")
        finally:
            tsrv.stop()
    else:
        print("[w6] SKIP tokenizer phase: no local tokenizer.json found")

    # =====================================================================
    # G. v2 (BQ350002) concurrency + pool fork parity
    # =====================================================================
    v2 = create_v2_path()
    if v2:
        print(f"[w6] v2 model: {v2}", flush=True)
        v2_prompts = [lcg(100, 1), lcg(300, 2), lcg(400, 3), lcg(500, 4)]
        P2 = lcg(256, 0)
        v2_forks = [P2 + lcg(12, 30 + i) for i in range(2)]
        v2_leg = Server([], model=v2, label="v2_leg", max_new=16)
        try:
            ref_v2 = [json_request(v2_leg.port, json_payload(p, 8))["json"]["token_ids"] for p in v2_prompts]
            ref_v2_forks = [json_request(v2_leg.port, json_payload(p, 8))["json"]["token_ids"] for p in v2_forks]
        finally:
            v2_leg.stop()
        v2_iso = Server(["--slots", "4", "--prefix-pool", "0"], model=v2, label="v2_iso", max_new=16)
        try:
            h = health(v2_iso.port)
            check(h.get("model_format") == "BQ350002", f"v2 /health model_format=BQ350002 (got {h.get('model_format')})")
            payloads = [sse_payload(p, 8) for p in v2_prompts]
            ths, outs, errs = run_pool(v2_iso.port, payloads)
            for t in ths:
                t.join()
            check(all(e is None for e in errs), f"v2 4 concurrent SSE completed ({errs})")
            for i in range(4):
                r = outs[i]
                ok = (r is not None and r["status_line"].startswith("HTTP/1.1 200") and
                      r["tokens"] == ref_v2[i] and r["hdrs"].get("x-prefix-reused") == "0")
                check(ok, f"v2 slot {i} (len={len(v2_prompts[i])}) concurrent SSE == sequential B=1 greedy")
                if not ok and r is not None:
                    print("   ref:", ref_v2[i], "\n   got:", r["tokens"], flush=True)
        finally:
            v2_iso.stop()
        v2_pool = Server(["--slots", "4"], model=v2, label="v2_pool", max_new=16)
        try:
            pr = json_request(v2_pool.port, json_payload(P2, 1))
            check(pr["hdrs"].get("x-prefix-reused") == "0", "v2 pool prime common prefix reuse=0")
            payloads = [sse_payload(p, 8) for p in v2_forks]
            ths, outs, errs = run_pool(v2_pool.port, payloads)
            for t in ths:
                t.join()
            check(all(e is None for e in errs), f"v2 concurrent forks completed ({errs})")
            for i in range(2):
                r = outs[i]
                ok = (r is not None and r["status_line"].startswith("HTTP/1.1 200") and
                      r["hdrs"].get("x-prefix-reused") == "1" and r["tokens"] == ref_v2_forks[i])
                check(ok, f"v2 fork {i}: reuse=1 tokens == legacy v2 full-prefill baseline")
                if not ok and r is not None:
                    print("   ref:", ref_v2_forks[i], "\n   got:", r["tokens"], flush=True)
            h = health(v2_pool.port)
            check(h.get("model_format") == "BQ350002" and h.get("prefix_cache_hits", 0) >= 2,
                  f"v2 pool health format+hit count ({h.get('model_format')}, hits={h.get('prefix_cache_hits')})")
        finally:
            v2_pool.stop()
    else:
        print("[w6] SKIP v2 phase: v2 BQ350002 model not found")

    # =====================================================================
    # H. RSS: --slots 4 at --max-seq 16384 with a full 16K prefill
    # =====================================================================
    rss_srv = Server(["--slots", "4", "--prefix-pool", "4"], label="rss16k", max_seq=16384, max_new=1, time_rss=True)
    try:
        h = health(rss_srv.port)
        check(h.get("total_slots") == 4, "16K server has 4 slots")
        p16 = lcg(16384, 0)
        t0 = time.time()
        r = json_request(rss_srv.port, json_payload(p16, 1), timeout=600.0)
        dt = time.time() - t0
        check(r["status_line"].startswith("HTTP/1.1 200") and len(r["json"].get("token_ids", [])) == 1,
              f"16K prefill on slot succeeded in {dt:.1f}s")
        hh = health(rss_srv.port)
        check(hh.get("active_slots") == 0 and hh.get("free_slots") == 4 and hh.get("prefix_cache_size", 0) >= 1,
              f"16K health after prefill: active/free/cache_size={hh.get('active_slots')}/{hh.get('free_slots')}/{hh.get('prefix_cache_size')}")
    finally:
        rss_srv.stop()
    if rss_srv.rss_bytes is not None:
        gb = rss_srv.rss_bytes / (1024.0 ** 3)
        check(rss_srv.rss_bytes < 16 * 1024 ** 3,
              f"--slots 4 at 16K max RSS {gb:.2f} GiB < 16 GiB (target <14-16 GB, 48 GB machine)")
    else:
        check(False, "could not read /usr/bin/time -l max RSS for 16K run")

    shutil.rmtree(TMP, ignore_errors=True)
    if FAILS:
        print(f"\nFAILED ({len(FAILS)} checks):", flush=True)
        for f in FAILS:
            print("  -", f, flush=True)
        return 1
    print("\nALL MULTISLOT TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"FAIL: exception {type(e).__name__}: {e}", flush=True)
        shutil.rmtree(TMP, ignore_errors=True)
        sys.exit(1)
