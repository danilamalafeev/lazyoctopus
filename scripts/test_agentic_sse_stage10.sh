#!/usr/bin/env bash
# T23 Stage 10 live verification: OpenCode-style multi-turn agentic SSE stress
# test against `bonsai2_llm --serve` (shared 4K system prefix + 3 turns with
# prefix reuse + stop sequences + usage accounting).
#
# Scenario (all deterministic greedy, prompt_ids extension):
#   Turn 1: prompt1 = system(4096) + user1(64)              -> full prefill, X-Prefix-Reused: 0
#   Turn 2: prompt2 = prompt1 + gen(T1) + user2(64)         -> reuse snapshot p1, suffix prefill
#   Turn 3: prompt3 = prompt2 + gen(T2) + user3(64)         -> reuse snapshot p2, suffix prefill
#           (stream_options.include_usage: verify usage chunk counts)
#   NS-reuse: prompt3 + [extra] non-stream                  -> reuse snapshot p3, prefix_reused true
#   Full baselines for Turn 3 (stream) and Turn 2 (non-stream): snapshot is no longer a
#           strict prefix (P <= snap_len) -> full prefill, X-Prefix-Reused: 0; tokens must
#           match the reused turns bit-exactly.
#   Stop sequences: short prompt baseline, stop string (non-stream), stop array (stream +
#           usage), no-stop control -> truncation before matched token, finish_reason=stop.
#
# Also records per-request server TTFT (`[serve] req#... ttft=`), client SSE TTFT/wall,
# prefix-reuse TTFT speedup vs full-prefill baseline, server RSS stability across turns,
# and /health before/after.  Generates the 4096-token system prefix CSV with the same LCG
# as scripts/bench_daemon.py prompt_csv() (tokens in [100, 50100), well below EOS 248044).
#
# Exit 0 = PASS, non-zero = FAIL. Requires bash, python3 (stdlib only).
# Run ONLY when the single-GPU bench daemon is idle (starts/stops model process).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
MTP="${MTP:-$ROOT/models/bonsai-2.5-27b-mtp.bm2}"
MAX_SEQ="${T23_MAX_SEQ:-16384}"
MAX_NEW="${T23_MAX_NEW:-64}"
SYSTEM_LEN="${T23_SYSTEM_LEN:-4096}"
USER_LEN="${T23_USER_LEN:-64}"
TURN_MAX_TOKENS="${T23_TURN_MAX_TOKENS:-8}"

[ -x "$BIN" ] || { echo "FAIL: missing binary $BIN (run ./scripts/quiet_build.sh)"; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: missing model $MODEL"; exit 1; }

echo "[T23] worktree: $ROOT"
echo "[T23] model: $MODEL | max_seq=$MAX_SEQ | system=$SYSTEM_LEN | user=$USER_LEN | turn_max_tokens=$TURN_MAX_TOKENS"

python3 - "$ROOT" "$BIN" "$MODEL" "$MTP" "$MAX_SEQ" "$MAX_NEW" "$SYSTEM_LEN" "$USER_LEN" "$TURN_MAX_TOKENS" <<'PY'
import json, os, re, shutil, socket, subprocess, sys, tempfile, time, urllib.request

root, binp, model, mtp, max_seq, max_new, sys_len, user_len, turn_max = sys.argv[1:10]
max_seq, max_new, sys_len, user_len, turn_max = map(int, (max_seq, max_new, sys_len, user_len, turn_max))

def lcg_ids(n, base=0):
    # Same formula as scripts/bench_daemon.py prompt_csv(): [100, 50100)
    return [((i * 1103515245 + 12345) % 50000) + 100 for i in range(n)]

def user_ids(turn, n):
    # Deterministic per-turn user tokens in [200, 40200), disjoint-ish and < vocab/EOS.
    return [((j * 7919 + turn * 104729 + 13) % 40000) + 200 for j in range(n)]

def pick_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p

port = pick_port()
srv_args = [binp, "--model", model]
use_mtp = os.path.isfile(mtp)
if use_mtp:
    srv_args += ["--mtp", mtp]
srv_args += ["--serve", str(port), "--max-seq", str(max_seq), "--max-new", str(max_new)]

tmpdir = tempfile.mkdtemp(prefix="t23_agentic_")
err_path = os.path.join(tmpdir, "server.err")
out_path = os.path.join(tmpdir, "server.out")
err_f = open(err_path, "wb")
out_f = open(out_path, "wb")
print(f"[T23] starting: {' '.join(srv_args)} (port {port}, mtp={'yes' if use_mtp else 'no'})", flush=True)
proc = subprocess.Popen(srv_args, cwd=root, stdout=out_f, stderr=err_f)

fails = []
def check(cond, msg):
    if cond:
        print(f"PASS: {msg}", flush=True)
    else:
        print(f"FAIL: {msg}", flush=True)
        fails.append(msg)
    return cond

def health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200 and b'"status":"ok"' in r.read()
    except Exception:
        return False

def wait_health(deadline=240.0):
    t0 = time.time()
    while time.time() - t0 < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        if health():
            return
        time.sleep(0.5)
    raise RuntimeError("server /health timeout")

def rss_mb():
    try:
        p = subprocess.run(["ps", "-o", "rss=", "-p", str(proc.pid)],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5)
        kb = int(p.stdout.strip().splitlines()[0].strip())
        return kb / 1024.0
    except Exception:
        return None

def read_err_text():
    try:
        err_f.flush()
        return open(err_path, "r", errors="replace").read()
    except OSError:
        return ""

def post(payload):
    """Raw HTTP/1.1 POST to /v1/chat/completions. Returns parsed response dict."""
    body = json.dumps(payload).encode()
    req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
           b"Content-Type: application/json\r\n"
           b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    s = socket.create_connection(("127.0.0.1", port), timeout=300)
    s.settimeout(300)
    t_send = time.perf_counter()
    s.sendall(req)
    raw = b""
    hdr_end = None
    status = None
    headers = {}
    # --- read headers first (support streaming line-by-line) ---
    buf = b""
    while hdr_end is None:
        chunk = s.recv(65536)
        if not chunk:
            s.close()
            raise RuntimeError("connection closed before HTTP headers")
        raw += chunk
        hdr_end = raw.find(b"\r\n\r\n")
        if hdr_end is not None:
            head = raw[:hdr_end].decode("latin-1", "replace")
            body_rest = raw[hdr_end + 4:]
            lines = head.split("\r\n")
            status = lines[0]
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
    stream = payload.get("stream", False)
    result = {
        "status": status,
        "headers": headers,
        "prefix_hdr": headers.get("x-prefix-reused"),
        "tokens": [],
        "content_tokens": [],
        "finish": None,
        "prefix_body": None,
        "usage": None,
        "role_seen": False,
        "done_seen": False,
        "t_send": t_send,
        "t_first_tok": None,
        "t_end": None,
        "wall_ms": None,
        "ttft_client_ms": None,
    }
    if stream:
        buf = body_rest
        last_event_after_done = False
        def handle_line(line, now):
            line = line.strip()
            if not line:
                return
            if not line.startswith(b"data: "):
                return
            p = line[6:].strip()
            if p == b"[DONE]":
                result["done_seen"] = True
                result["t_end"] = now
                return
            ev = json.loads(p.decode())
            chs = ev.get("choices") or []
            if "token_id" in ev:
                tk = int(ev["token_id"])
                result["tokens"].append(tk)
                if result["t_first_tok"] is None:
                    result["t_first_tok"] = now
            if not chs:
                if "usage" in ev:
                    result["usage"] = ev["usage"]
                return
            ch = chs[0]
            delta = ch.get("delta") or {}
            if delta.get("role") == "assistant":
                result["role_seen"] = True
            if delta.get("content") not in (None, ""):
                result["content_tokens"].append(int(delta["content"]))
            if ch.get("finish_reason"):
                result["finish"] = ch["finish_reason"]
            if "prefix_reused" in ev:
                result["prefix_body"] = bool(ev["prefix_reused"])
        while True:
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                handle_line(line, time.perf_counter())
                if result["done_seen"]:
                    break
            if result["done_seen"]:
                break
            chunk = s.recv(65536)
            now = time.perf_counter()
            if not chunk:
                break
            buf += chunk
        if result["t_end"] is None:
            result["t_end"] = time.perf_counter()
    else:
        chunks = [body_rest]
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        now = time.perf_counter()
        result["t_end"] = now
        result["t_first_tok"] = now
        full = b"".join(chunks)
        d = json.loads(full.decode())
        result["json"] = d
        result["tokens"] = [int(x) for x in d.get("token_ids", [])]
        if "prefix_reused" in d:
            result["prefix_body"] = bool(d["prefix_reused"])
        result["usage"] = d.get("usage")
        result["finish"] = d["choices"][0].get("finish_reason")
        result["content_str"] = d["choices"][0]["message"]["content"]
    s.close()
    result["wall_ms"] = (result["t_end"] - t_send) * 1e3
    result["ttft_client_ms"] = ((result["t_first_tok"] or result["t_end"]) - t_send) * 1e3
    return result

def pct(a, b):
    return 100.0 * a / b if b else 0.0

try:
    wait_health()
    check(True, f"/health ok on 127.0.0.1:{port} (mtp={'loaded; base decode path' if use_mtp else 'no'})")
    rss_boot = rss_mb()

    sys_ids = lcg_ids(sys_len)
    u1, u2, u3 = user_ids(1, user_len), user_ids(2, user_len), user_ids(3, user_len)
    p1 = sys_ids + u1
    print(f"[T23] system prefix {len(sys_ids)} tok + user {user_len} tok -> Turn1 prompt {len(p1)} tok", flush=True)

    n_reqs = 0
    # ---------------- Turn 1: full prefill of shared 4K system prefix ----------------
    t1 = post({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": turn_max, "prompt_ids": p1}); n_reqs += 1
    check(t1["status"].startswith("HTTP/1.1 200"), f"Turn1 stream HTTP status {t1['status']}")
    check(t1["prefix_hdr"] == "0", f"Turn1 X-Prefix-Reused == 0 (got {t1['prefix_hdr']})")
    check(t1["prefix_body"] is False, f"Turn1 SSE prefix_reused false (got {t1['prefix_body']})")
    check(t1["role_seen"], "Turn1 SSE starts with delta.role=assistant")
    check(t1["done_seen"], "Turn1 SSE terminates with data: [DONE]")
    check(len(t1["tokens"]) >= 1, f"Turn1 generated {len(t1['tokens'])} tokens: {t1['tokens']}")
    check(t1["content_tokens"] == t1["tokens"], "Turn1 delta.content matches token_id sequence")
    exp_fin = "length" if len(t1["tokens"]) >= turn_max else "stop"
    check(t1["finish"] == exp_fin, f"Turn1 finish_reason={t1['finish']} (expected {exp_fin})")
    T1 = t1["tokens"]
    rss_t1 = rss_mb()
    print(f"[T23] Turn1: prompt={len(p1)} gen={len(T1)} ttft(stderr/server)={(read_err_text() and 'see below') or ''} client_ttft={t1['ttft_client_ms']:.1f}ms wall={t1['wall_ms']:.1f}ms rss={rss_t1 and round(rss_t1,1)}MB", flush=True)

    # ---------------- Turn 2: strict extension of prompt1 -> prefix reuse ------------
    p2 = p1 + T1 + u2
    t2 = post({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": turn_max, "prompt_ids": p2}); n_reqs += 1
    check(t2["status"].startswith("HTTP/1.1 200"), f"Turn2 stream HTTP status {t2['status']}")
    check(t2["prefix_hdr"] == "1", f"Turn2 X-Prefix-Reused == 1 (got {t2['prefix_hdr']})")
    check(t2["prefix_body"] is True, f"Turn2 SSE prefix_reused true (got {t2['prefix_body']})")
    check(t2["role_seen"] and t2["done_seen"], "Turn2 SSE role chunk + [DONE]")
    check(t2["content_tokens"] == t2["tokens"], "Turn2 delta.content matches token_id sequence")
    exp_fin = "length" if len(t2["tokens"]) >= turn_max else "stop"
    check(t2["finish"] == exp_fin, f"Turn2 finish_reason={t2['finish']} (expected {exp_fin})")
    T2 = t2["tokens"]
    rss_t2 = rss_mb()
    print(f"[T23] Turn2: prompt={len(p2)} (reuse {len(p1)} + suffix {len(p2)-len(p1)}) gen={len(T2)} client_ttft={t2['ttft_client_ms']:.1f}ms wall={t2['wall_ms']:.1f}ms rss={rss_t2 and round(rss_t2,1)}MB", flush=True)

    # ---------------- Turn 3: strict extension of prompt2 + include_usage -------------
    p3 = p2 + T2 + u3
    t3 = post({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": turn_max,
               "stream_options": {"include_usage": True}, "prompt_ids": p3}); n_reqs += 1
    check(t3["status"].startswith("HTTP/1.1 200"), f"Turn3 stream HTTP status {t3['status']}")
    check(t3["prefix_hdr"] == "1", f"Turn3 X-Prefix-Reused == 1 (got {t3['prefix_hdr']})")
    check(t3["prefix_body"] is True, f"Turn3 SSE prefix_reused true (got {t3['prefix_body']})")
    check(t3["role_seen"] and t3["done_seen"], "Turn3 SSE role chunk + [DONE]")
    check(t3["content_tokens"] == t3["tokens"], "Turn3 delta.content matches token_id sequence")
    T3 = t3["tokens"]
    exp_fin = "length" if len(T3) >= turn_max else "stop"
    check(t3["finish"] == exp_fin, f"Turn3 finish_reason={t3['finish']} (expected {exp_fin})")
    u = t3["usage"]
    check(isinstance(u, dict) and u.get("prompt_tokens") == len(p3) and
          u.get("completion_tokens") == len(T3) and
          u.get("total_tokens") == len(p3) + len(T3),
          f"Turn3 usage chunk counts: prompt_tokens={u and u.get('prompt_tokens')}=={len(p3)}, "
          f"completion_tokens={u and u.get('completion_tokens')}=={len(T3)}, "
          f"total_tokens={u and u.get('total_tokens')}=={len(p3)+len(T3)}")
    rss_t3 = rss_mb()
    print(f"[T23] Turn3: prompt={len(p3)} (reuse {len(p2)} + suffix {len(p3)-len(p2)}) gen={len(T3)} client_ttft={t3['ttft_client_ms']:.1f}ms wall={t3['wall_ms']:.1f}ms rss={rss_t3 and round(rss_t3,1)}MB", flush=True)

    # ---------------- non-stream reuse (prefix_reused:true + token_ids/content) -------
    extra = [4321]
    p3n = p3 + extra
    r4 = post({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 1, "prompt_ids": p3n}); n_reqs += 1
    check(r4["status"].startswith("HTTP/1.1 200"), f"NS-reuse HTTP status {r4['status']}")
    check(r4["prefix_hdr"] == "1", f"NS-reuse X-Prefix-Reused == 1 (got {r4['prefix_hdr']})")
    check(r4["prefix_body"] is True, f"NS-reuse body prefix_reused:true (got {r4['prefix_body']})")
    check(len(r4["tokens"]) == 1, f"NS-reuse generated {len(r4['tokens'])} token: {r4['tokens']}")
    check(r4.get("content_str") == ",".join(map(str, r4["tokens"])), "NS-reuse content == token_ids CSV")
    u4 = r4["usage"]
    check(isinstance(u4, dict) and u4.get("prompt_tokens") == len(p3n) and
          u4.get("completion_tokens") == len(r4["tokens"]) and
          u4.get("total_tokens") == len(p3n) + len(r4["tokens"]),
          f"NS-reuse usage counts match ({u4})")
    j4 = r4["json"]
    check(j4.get("object") == "chat.completion" and j4["choices"][0]["message"]["role"] == "assistant",
          "NS-reuse chat.completion shape valid")
    print(f"[T23] NS-reuse: prompt={len(p3n)} (reuse {len(p3)} + suffix 1) token={r4['tokens']} wall={r4['wall_ms']:.1f}ms", flush=True)

    # ---------------- full-prefill baseline: Turn3 (stream) and Turn2 (non-stream) ----
    r5 = post({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": turn_max,
               "stream_options": {"include_usage": True}, "prompt_ids": p3}); n_reqs += 1
    check(r5["status"].startswith("HTTP/1.1 200"), f"Turn3 baseline HTTP status {r5['status']}")
    check(r5["prefix_hdr"] == "0", f"Turn3 full baseline X-Prefix-Reused == 0 (got {r5['prefix_hdr']})")
    check(r5["tokens"] == T3, f"Turn3 prefix-reuse tokens == full-prefill baseline tokens (len {len(T3)} vs {len(r5['tokens'])})")
    u5 = r5["usage"]
    check(isinstance(u5, dict) and u5.get("prompt_tokens") == len(p3) and
          u5.get("completion_tokens") == len(r5["tokens"]),
          "Turn3 baseline usage counts valid")
    r6 = post({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": turn_max, "prompt_ids": p2}); n_reqs += 1
    check(r6["status"].startswith("HTTP/1.1 200"), f"Turn2 baseline HTTP status {r6['status']}")
    check(r6["prefix_hdr"] == "0", f"Turn2 full baseline X-Prefix-Reused == 0 (got {r6['prefix_hdr']})")
    check(r6["tokens"] == T2, f"Turn2 prefix-reuse tokens == full-prefill baseline tokens (len {len(T2)} vs {len(r6['tokens'])})")
    check(r6.get("content_str") == ",".join(map(str, T2)), "Turn2 non-stream content == stream SSE tokens")
    check(r6["prefix_body"] is False, "Turn2 full baseline prefix_reused:false")
    rss_base = rss_mb()
    print(f"[T23] baselines: Turn3 full client_ttft={r5['ttft_client_ms']:.1f}ms wall={r5['wall_ms']:.1f}ms | Turn2 full wall={r6['wall_ms']:.1f}ms rss={rss_base and round(rss_base,1)}MB", flush=True)

    # ---------------- stop sequences ------------------------------------------------
    sp = [760, 6511, 314, 9338, 369]
    base = post({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 8, "prompt_ids": sp}); n_reqs += 1
    check(base["status"].startswith("HTTP/1.1 200"), f"stop baseline HTTP status {base['status']}")
    ids = base["tokens"]
    check(len(ids) >= 1, f"stop baseline tokens={ids} finish={base['finish']}")
    exp_base_fin = "length" if len(ids) >= 8 else "stop"
    check(base["finish"] == exp_base_fin, f"stop baseline finish_reason={base['finish']} (expected {exp_base_fin})")
    k = min(3, len(ids) - 1) if len(ids) >= 2 else 0
    stop_tok = ids[k] if ids else 0
    expected_prefix = ids[:k]
    print(f"[T23] stop test: baseline ids={ids} stop_tok={stop_tok} (index {k}) expected emitted={expected_prefix}", flush=True)

    s_str = post({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 8,
                  "stop": str(stop_tok), "prompt_ids": sp}); n_reqs += 1
    check(s_str["status"].startswith("HTTP/1.1 200"), f"stop string HTTP status {s_str['status']}")
    check(s_str["tokens"] == expected_prefix, f"stop string truncates before matched token: emitted {s_str['tokens']} == {expected_prefix}")
    check(s_str["finish"] == "stop", f"stop string finish_reason=stop (got {s_str['finish']})")
    check(s_str.get("content_str") == ",".join(map(str, expected_prefix)), "stop string content == emitted token_ids")

    s_arr = post({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": 8,
                  "stream_options": {"include_usage": True},
                  "stop": ["__nonexistent_stop_98765__", str(stop_tok)], "prompt_ids": sp}); n_reqs += 1
    check(s_arr["status"].startswith("HTTP/1.1 200"), f"stop array stream HTTP status {s_arr['status']}")
    check(s_arr["tokens"] == expected_prefix, f"stop array (stream) truncates before matched token: emitted {s_arr['tokens']} == {expected_prefix}")
    check(s_arr["finish"] == "stop", f"stop array finish_reason=stop (got {s_arr['finish']})")
    ua = s_arr["usage"]
    check(isinstance(ua, dict) and ua.get("prompt_tokens") == len(sp) and
          ua.get("completion_tokens") == len(s_arr["tokens"]) and
          ua.get("total_tokens") == len(sp) + len(s_arr["tokens"]),
          f"stop array usage counts valid ({ua})")

    s_ctl = post({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 8, "prompt_ids": sp}); n_reqs += 1
    check(s_ctl["status"].startswith("HTTP/1.1 200"), f"stop control HTTP status {s_ctl['status']}")
    check(s_ctl["tokens"] == ids, f"no-stop control tokens == baseline ({s_ctl['tokens']} == {ids})")
    check(s_ctl["finish"] == exp_base_fin, f"no-stop control finish_reason={s_ctl['finish']} (expected {exp_base_fin})")
    rss_end = rss_mb()

    # ---------------- server stderr log: req# fields + server TTFT -------------------
    err = read_err_text()
    req_re = re.compile(
        r"\[serve\] req#(\d+) prompt=(\d+) reuse=(\d+) suffix=(\d+) max_tokens=(\d+) stream=(\d) gen=(\d+) "
        r"ttft=([0-9.]+)ms finish=(\w+) client_disconnected=(\d) stop_seqs=(\d+) sampling=greedy")
    reqs = req_re.findall(err)
    check(len(reqs) == n_reqs, f"server logged {len(reqs)}/{n_reqs} [serve] request lines")
    check("loopback-only" in err, "server log confirms loopback-only bind")
    if len(reqs) == n_reqs:
        by_id = {int(r[0]): r for r in reqs}
        def st_ttft(i):
            return float(by_id[i][7])
        # request→expected (prompt, reuse, suffix)
        exp = {
            1: (len(p1), 0, len(p1)),
            2: (len(p2), len(p1), len(p2) - len(p1)),
            3: (len(p3), len(p2), len(p3) - len(p2)),
            4: (len(p3n), len(p3), 1),
            5: (len(p3), 0, len(p3)),
            6: (len(p2), 0, len(p2)),
        }
        for rid, (ep, er, es) in exp.items():
            r = by_id[rid]
            check(int(r[1]) == ep and int(r[2]) == er and int(r[3]) == es,
                  f"req#{rid} log prompt={r[1]} reuse={r[2]} suffix={r[3]} (expected {ep}/{er}/{es})")
        disconn = [int(r[9]) for r in reqs]
        check(all(d == 0 for d in disconn), f"all requests completed without client disconnect ({disconn})")
        t1_s, t2_s, t3_s = st_ttft(1), st_ttft(2), st_ttft(3)
        t3f_s, t2f_s = st_ttft(5), st_ttft(6)
        sp3 = t3f_s / t3_s if t3_s > 0 else 0.0
        sp2 = t2f_s / t2_s if t2_s > 0 else 0.0
        print(f"[T23] server TTFT (stderr): Turn1 full={t1_s:.1f}ms | Turn2 reuse={t2_s:.1f}ms vs full={t2f_s:.1f}ms ({sp2:.2f}x speedup, suffix {len(p2)-len(p1)} tok)", flush=True)
        print(f"[T23] server TTFT (stderr): Turn3 reuse={t3_s:.1f}ms vs full={t3f_s:.1f}ms ({sp3:.2f}x speedup, suffix {len(p3)-len(p2)} tok)", flush=True)
        print(f"[T23] prefix reuse speedup: Turn2={sp2:.2f}x, Turn3={sp3:.2f}x (full/suffix-only prefill)", flush=True)
        check(t2_s > 0 and sp2 >= 1.5, f"Turn2 prefix reuse speedup {sp2:.2f}x >= 1.5x")
        check(t3_s > 0 and sp3 >= 1.5, f"Turn3 prefix reuse speedup {sp3:.2f}x >= 1.5x")
        # stop req lines: req#8 (string non-stream), req#9 (array stream), req#10 (control), req#7 baseline
        r9 = by_id[9]
        check(int(r9[10]) == 2, f"req#9 log stop_seqs=2 (got {r9[10]})")
        check(r9[8] == "stop", f"req#9 log finish=stop (got {r9[8]})")
    # ---------------- memory stability + final health --------------------------------
    if rss_boot and rss_t1 and rss_t3 and rss_end:
        print(f"[T23] server RSS: boot={rss_boot:.0f}MB Turn1={rss_t1:.0f}MB Turn2={rss_t2:.0f}MB Turn3={rss_t3:.0f}MB post-baselines={rss_base:.0f}MB end={rss_end:.0f}MB", flush=True)
        check(rss_t3 <= rss_t1 * 1.15 + 256.0, f"RSS stable Turn1->Turn3 ({rss_t1:.0f}->{rss_t3:.0f}MB)")
        check(rss_end <= rss_t1 * 1.15 + 512.0, f"RSS stable Turn1->end ({rss_t1:.0f}->{rss_end:.0f}MB)")
        check(rss_end < 40960.0, f"RSS below 40GB cap ({rss_end:.0f}MB)")
    else:
        check(False, "could not sample server RSS via ps")
    check(health(), "/health still ok after 3 agentic turns + baselines + stop tests")
    check(proc.poll() is None, "server process still alive (no crash/timeout)")

    if fails:
        print(f"\n[T23] FAILED ({len(fails)} checks):", flush=True)
        for f in fails:
            print("  -", f, flush=True)
        print("--- server stderr tail ---", flush=True)
        print(err[-2000:], flush=True)
    else:
        print(f"\n[T23] ALL AGENTIC SSE TESTS PASSED (port {port})", flush=True)
finally:
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    except Exception:
        pass
    try:
        err_f.close(); out_f.close()
    except Exception:
        pass
    shutil.rmtree(tmpdir, ignore_errors=True)

sys.exit(0 if not fails else 1)
PY
