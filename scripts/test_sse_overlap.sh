#!/usr/bin/env bash
# T25 (b) live timing + parity test for pipelined --serve decode (host SSE
# streaming overlapped with GPU decode command buffers).
#
# Runs the same streaming request against two server instances:
#   baseline   BONSAI2_SERVE_ASYNC_DEPTH=1 (issue 1 CB, wait, emit -> serialized)
#   pipelined  default (BONSAI2_SERVE_ASYNC_DEPTH=4, CBs kept in flight ahead)
# and measures: request TTFT, per-token SSE inter-chunk latency (median/mean),
# decode wall tok/s, end-to-end request wall tok/s. Asserts bit-exact greedy
# token parity between both paths and between stream:true / stream:false.
#
# Exit 0 = parity + non-regression PASS. Requires bash, python3 (stdlib only).
# Run ONLY when the single-GPU bench daemon is idle (starts/stops model procs).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
PROMPT_LEN="${T25_PROMPT_LEN:-128}"
MAX_TOKENS="${T25_MAX_TOKENS:-64}"
T25_RUNS="${T25_RUNS:-2}"
[ -x "$BIN" ] || { echo "FAIL: missing binary $BIN (run ./scripts/quiet_build.sh)"; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: missing model $MODEL"; exit 1; }
echo "[T25] worktree: $ROOT"
echo "[T25] model: $MODEL | prompt_len=$PROMPT_LEN max_tokens=$MAX_TOKENS runs=$T25_RUNS"
python3 - "$BIN" "$MODEL" "$PROMPT_LEN" "$MAX_TOKENS" "$T25_RUNS" <<'PY'
import json, os, socket, statistics, subprocess, sys, time, urllib.request

binp, model, plen, max_new, nruns = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
cwd = os.path.dirname(os.path.dirname(os.path.abspath(binp)))
prompt = [((i * 1103515245 + 12345) % 50000) + 100 for i in range(plen)]

def pick_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p

def wait_health(port, proc, deadline=240.0):
    t0 = time.time()
    while time.time() - t0 < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server /health timeout")

def sse_request(port, stream, max_tokens):
    body = json.dumps({"model": "bonsai-2.5-27b", "stream": stream,
                       "max_tokens": max_tokens, "prompt_ids": prompt}).encode()
    req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
           b"Content-Type: application/json\r\n"
           b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    s = socket.create_connection(("127.0.0.1", port), timeout=180)
    s.settimeout(180)
    t_send = time.perf_counter()
    s.sendall(req)
    buf = b""
    raw = b""
    tokens = []
    t_tok = []
    t_end = None
    if stream:
        while True:
            chunk = s.recv(4096)
            now = time.perf_counter()
            if not chunk:
                t_end = now
                break
            raw += chunk
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if line.startswith(b"data: [DONE]"):
                    t_end = now
                elif line.startswith(b"data: "):
                    try:
                        ev = json.loads(line[6:].decode())
                    except Exception:
                        continue
                    chs = ev.get("choices") or []
                    if not chs:
                        continue
                    if "token_id" in ev:
                        tokens.append(int(ev["token_id"]))
                        t_tok.append(now)
            if t_end is not None:
                break
    else:
        while True:
            chunk = s.recv(4096)
            now = time.perf_counter()
            if not chunk:
                t_end = now
                break
            raw += chunk
        head, _, payload = raw.partition(b"\r\n\r\n")
        d = json.loads(payload.decode())
        tokens = [int(x) for x in d.get("token_ids", [])]
        t_tok = [now] * len(tokens)
    s.close()
    return {"tokens": tokens, "t_tok": t_tok, "t_send": t_send, "t_end": t_end or time.perf_counter(),
            "status": raw.split(b"\r\n", 1)[0].decode("latin-1", "replace")}

def run_depth(label, depth):
    port = pick_port()
    env = os.environ.copy()
    if depth is not None:
        env["BONSAI2_SERVE_ASYNC_DEPTH"] = str(depth)
    else:
        env.pop("BONSAI2_SERVE_ASYNC_DEPTH", None)
    proc = subprocess.Popen([binp, "--model", model, "--serve", str(port),
                             "--max-seq", "1024", "--max-new", str(max_new)],
                            cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        wait_health(port, proc)
        # warm-up (also primes shaders / prefix snapshot state)
        sse_request(port, True, 4)
        samples = []
        stream_tokens = None
        for _ in range(nruns):
            r = sse_request(port, True, max_new)
            assert r["status"].startswith("HTTP/1.1 200"), r["status"]
            if stream_tokens is None:
                stream_tokens = r["tokens"]
            assert r["tokens"] == stream_tokens, f"{label}: non-deterministic greedy tokens"
            ttft = r["t_tok"][0] - r["t_send"]
            intervals = [(b - a) * 1e3 for a, b in zip(r["t_tok"], r["t_tok"][1:])]
            wall_dec = r["t_tok"][-1] - r["t_tok"][0]
            wall_tot = r["t_end"] - r["t_send"]
            samples.append({
                "ttft_ms": ttft * 1e3,
                "ichunk_med_ms": statistics.median(intervals) if intervals else 0.0,
                "ichunk_mean_ms": statistics.mean(intervals) if intervals else 0.0,
                "dec_wall_tok_s": (len(r["tokens"]) - 1) / wall_dec if wall_dec > 0 else 0.0,
                "tot_wall_tok_s": len(r["tokens"]) / wall_tot if wall_tot > 0 else 0.0,
            })
        # non-stream path must produce the same greedy prefix
        ns = sse_request(port, False, min(8, max_new))
        assert ns["status"].startswith("HTTP/1.1 200"), ns["status"]
        assert ns["tokens"] == stream_tokens[:len(ns["tokens"])], (label, "non-stream/stream token mismatch", ns["tokens"], stream_tokens[:8])
        pick = lambda k: statistics.median([s[k] for s in samples])
        res = {k: pick(k) for k in samples[0]}
        res["tokens"] = stream_tokens
        res["label"] = label
        res["depth"] = depth
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

base = run_depth("baseline(depth=1)", 1)
pipe = run_depth("pipelined(default)", None)
for r in (base, pipe):
    print(f"[T25] {r['label']:20s} depth={r['depth']} tokens={len(r['tokens'])} "
          f"ttft={r['ttft_ms']:.1f}ms inter-chunk(med/mean)={r['ichunk_med_ms']:.2f}/{r['ichunk_mean_ms']:.2f}ms "
          f"decode-wall={r['dec_wall_tok_s']:.2f} tok/s total-wall={r['tot_wall_tok_s']:.2f} tok/s")
ok = True
if base["tokens"] != pipe["tokens"]:
    print(f"[T25] FAIL: greedy token parity mismatch baseline!=pipelined "
          f"({len(base['tokens'])} vs {len(pipe['tokens'])})")
    ok = False
else:
    print(f"[T25] PASS: greedy token parity exact ({len(pipe['tokens'])} tokens) across stream/non-stream and depths")
sp = pipe["dec_wall_tok_s"] / base["dec_wall_tok_s"] if base["dec_wall_tok_s"] else 0.0
sp_i = base["ichunk_med_ms"] / pipe["ichunk_med_ms"] if pipe["ichunk_med_ms"] else 0.0
print(f"[T25] decode wall speedup pipelined/baseline: {sp:.4f}x | inter-chunk median speedup: {sp_i:.4f}x")
if sp < 0.985:
    print(f"[T25] FAIL: pipelined decode wall regressed ({sp:.4f}x < 0.985x)")
    ok = False
print("[T25] OVERLAP TEST PASSED" if ok else "[T25] OVERLAP TEST FAILED")
sys.exit(0 if ok else 1)
PY
