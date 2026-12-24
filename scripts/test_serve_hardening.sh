#!/usr/bin/env bash
# T14 live safety/robustness tests: T04 prefix snapshot v2 fingerprint + T05 server hardening.
#
# Covers:
#   A) CLI rejections before serving: --bind 0.0.0.0 / :: / LAN IP, --serve + --save/load-prefix
#   B) 127.0.0.1 server: /health, /v1/models, /v1/models/<id>, unknown model 404
#   C) OpenAI SSE/JSON semantics: delta.role first chunk, stream_options.include_usage,
#      stop (string + array) truncation with finish_reason=stop, max_tokens -> finish_reason=length,
#      temperature/top_p accepted but greedy, non-stream shape
#   D) Malformed HTTP: oversized declared Content-Length -> 413 before body read,
#      Transfer-Encoding: chunked -> 501, header count/line caps -> 431,
#      JSON nesting depth cap -> 400, non-finite number -> 400, bad Content-Length -> 400
#   E) Abrupt client disconnect mid-SSE: generation aborts, log has client_disconnected=1,
#      server stays alive and /health responds promptly (measured)
#   F) T04 snapshot: save v2 snapshot, header magic/version/fingerprint check, tampered
#      fingerprint byte on a copy -> --load-prefix rejected with clear error, good load works
#
# Exit 0 = PASS, non-zero = FAIL. Requires bash, curl, python3 (stdlib only).
# Run when the single-GPU bench daemon is idle (starts/stops model processes itself).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
MODEL_ID="bonsai-2.5-27b"

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "PASS: $*"; }

[ -x "$BIN" ] || fail "missing binary $BIN (run ./scripts/quiet_build.sh)"
[ -f "$MODEL" ] || fail "missing model $MODEL"

pick_port() {
  python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}
port_listening() {
  python3 - "$1" <<'PY'
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
    print("yes")
except OSError:
    print("no")
finally:
    s.close()
PY
}

DIR="$(mktemp -d "${TMPDIR:-/tmp}/t14_hardening.XXXXXX")" || fail "mktemp failed"
SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  rm -rf "$DIR"
}
trap cleanup EXIT

# ===========================================================================
# A) CLI rejections (must happen before model load / listening)
# ===========================================================================
expect_cli_reject() { # $1 label, $2 regex on stderr, rest = binary args after --model
  local label="$1" pat="$2"; shift 2
  python3 - "$ROOT" "$BIN" "$MODEL" "$pat" "$label" "$@" <<'PY' || fail "CLI rejection: $label"
import re, subprocess, sys, time
root, binp, model, pat, label = sys.argv[1:6]
extra = sys.argv[6:]
t0 = time.time()
try:
    p = subprocess.run([binp, "--model", model] + extra, cwd=root,
                       capture_output=True, text=True, timeout=30)
except subprocess.TimeoutExpired:
    sys.stderr.write("process did not exit promptly (validation must run before model load)\n")
    sys.exit(1)
err = (p.stderr or "") + (p.stdout or "")
if p.returncode == 0:
    sys.stderr.write("expected non-zero exit code, got 0\n" + err[-600:])
    sys.exit(1)
if not re.search(pat, err):
    sys.stderr.write(f"stderr missing /{pat}/\n" + err[-600:])
    sys.exit(1)
if time.time() - t0 > 20.0:
    sys.stderr.write("rejection took too long (must be pre-load)\n")
    sys.exit(1)
print(f"PASS: --bind/{label} rejected pre-load rc={p.returncode} ({err.strip().splitlines()[-1][:120]})")
PY
}

REJ_PORT="$(pick_port)" || fail "port pick failed"
expect_cli_reject "0.0.0.0" "loopback|Refusing" --serve "$REJ_PORT" --bind 0.0.0.0 --max-seq 256
expect_cli_reject "::" "loopback|Invalid --bind" --serve "$REJ_PORT" --bind "::" --max-seq 256
expect_cli_reject "192.168.1.10" "loopback|Refusing" --serve "$REJ_PORT" --bind 192.168.1.10 --max-seq 256
[ "$(port_listening "$REJ_PORT")" = "no" ] || fail "rejected --bind 0.0.0.0 still left port $REJ_PORT listening"
pass "no listener left on rejected port $REJ_PORT"
expect_cli_reject "serve+save-prefix" "cannot be combined" --serve "$REJ_PORT" --save-prefix "$DIR/x.bin" --max-seq 256
expect_cli_reject "serve+load-prefix" "cannot be combined" --serve "$REJ_PORT" --load-prefix "$DIR/x.bin" --max-seq 256

# ===========================================================================
# start server on 127.0.0.1
# ===========================================================================
SRV_PORT="${PORT:-$(pick_port)}" || fail "free port pick failed"
BASE="http://127.0.0.1:$SRV_PORT"
SRV_ARGS=(--model "$MODEL" --serve "$SRV_PORT" --max-seq 512 --max-new 16)
echo "[test] starting: $BIN ${SRV_ARGS[*]}"
"$BIN" "${SRV_ARGS[@]}" >"$DIR/server.out" 2>"$DIR/server.err" &
SRV_PID=$!

HEALTH_BODY=""
for _ in $(seq 1 240); do
  if HEALTH_BODY="$(curl -sf -m 2 "$BASE/health" 2>/dev/null)"; then
    break
  fi
  HEALTH_BODY=""
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    tail -n 20 "$DIR/server.err" >&2 || true
    fail "server exited before /health became ready"
  fi
  sleep 0.5
done
[ -n "$HEALTH_BODY" ] || { tail -n 20 "$DIR/server.err" >&2 || true; fail "/health timed out"; }
case "$HEALTH_BODY" in
  *'"status":"ok"'*) pass "/health -> $HEALTH_BODY" ;;
  *) fail "/health unexpected body: $HEALTH_BODY" ;;
esac
grep -q "loopback-only" "$DIR/server.err" || fail "server log missing loopback-only bind line"
pass "server log confirms loopback-only bind"

# ===========================================================================
# B) models endpoints
# ===========================================================================
curl -sf -m 10 "$BASE/v1/models" -o "$DIR/models.json" || fail "/v1/models request failed"
python3 - "$DIR/models.json" "$MODEL_ID" <<'PY' || fail "/v1/models payload invalid"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "list", d
ids = [m.get("id") for m in d.get("data", [])]
assert sys.argv[2] in ids, ids
PY
pass "/v1/models lists $MODEL_ID"

CODE="$(curl -s -m 10 -o "$DIR/model_one.json" -w '%{http_code}' "$BASE/v1/models/$MODEL_ID")"
[ "$CODE" = "200" ] || fail "GET /v1/models/$MODEL_ID -> HTTP $CODE"
python3 - "$DIR/model_one.json" "$MODEL_ID" <<'PY' || fail "model object invalid"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("id") == sys.argv[2], d
assert d.get("object") == "model", d
assert "created" in d and "owned_by" in d, d
PY
pass "GET /v1/models/$MODEL_ID -> model object"

CODE="$(curl -s -m 10 -o "$DIR/model_bad.json" -w '%{http_code}' "$BASE/v1/models/no-such-model")"
[ "$CODE" = "404" ] || fail "unknown model expected 404, got HTTP $CODE"
pass "GET /v1/models/no-such-model -> 404"

post_chat() { # $1 req json, $2 hdr, $3 body -> echoes http code
  curl -s -m 180 -D "$2" -o "$3" -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary @"$1" \
    "$BASE/v1/chat/completions"
}

# ===========================================================================
# C) OpenAI compatibility on deterministic short prompt
# ===========================================================================
PROMPT_JSON='[760, 6511, 314, 9338, 369]'
python3 - "$DIR/req_sse.json" "$PROMPT_JSON" <<'PY'
import json, sys
json.dump({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": 3,
           "stream_options": {"include_usage": True},
           "prompt_ids": json.loads(sys.argv[2])}, open(sys.argv[1], "w"))
PY
CODE="$(post_chat "$DIR/req_sse.json" "$DIR/sse.hdr" "$DIR/sse.out")"
[ "$CODE" = "200" ] || { cat "$DIR/sse.out" >&2; fail "SSE stream HTTP $CODE"; }
grep -qi '^Content-Type: text/event-stream' "$DIR/sse.hdr" || fail "SSE missing Content-Type"
python3 - "$DIR/sse.out" <<'PY' || fail "SSE compatibility check"
import json, sys
txt = open(sys.argv[1], "r", errors="replace").read()
lines = [ln for ln in txt.splitlines() if ln.strip()]
assert lines and lines[-1].startswith("data: [DONE]"), "missing terminal [DONE]"
events = []
for ln in txt.splitlines():
    if ln.startswith("data: "):
        p = ln[6:].strip()
        events.append(None if p == "[DONE]" else json.loads(p))
assert events[-1] is None, "DONE not last"
assert events[0] is not None and events[0]["choices"][0]["delta"].get("role") == "assistant", ("first chunk must be role assistant", events[0])
toks, finish, usage, finish_idx, usage_idx = [], None, None, None, None
for i, ev in enumerate(events[:-1]):
    assert ev.get("object") == "chat.completion.chunk", ev
    chs = ev.get("choices") or []
    if not chs:
        if "usage" in ev:
            usage = ev["usage"]; usage_idx = i
        continue
    ch = chs[0]
    if ch.get("finish_reason"):
        finish = ch["finish_reason"]; finish_idx = i
    d = ch.get("delta") or {}
    if "token_id" in ev:
        toks.append(int(ev["token_id"]))
    elif d.get("content") not in (None, ""):
        toks.append(int(d["content"]))
assert len(toks) >= 1, "no tokens streamed"
exp_finish = "length" if len(toks) >= 3 else "stop"
assert finish == exp_finish, (finish, exp_finish, len(toks))
assert usage is not None, "stream_options.include_usage missing usage chunk"
assert usage_idx is not None and finish_idx is not None and usage_idx > finish_idx, "usage chunk must follow finish chunk"
assert usage["prompt_tokens"] == 5, usage
assert usage["completion_tokens"] == len(toks), usage
assert usage["total_tokens"] == 5 + len(toks), usage
print(f"PASS: SSE role chunk + {len(toks)} tokens + finish_reason={finish} + usage chunk before [DONE]")
PY

# baseline non-stream max_tokens=4 (deterministic greedy reference)
python3 - "$DIR/req_ns4.json" "$PROMPT_JSON" <<'PY'
import json, sys
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 4,
           "prompt_ids": json.loads(sys.argv[2])}, open(sys.argv[1], "w"))
PY
CODE="$(post_chat "$DIR/req_ns4.json" "$DIR/ns4.hdr" "$DIR/ns4.out")"
[ "$CODE" = "200" ] || { cat "$DIR/ns4.out" >&2; fail "non-stream HTTP $CODE"; }
BASE_IDS="$(python3 - "$DIR/ns4.out" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "chat.completion", d
ids = d.get("token_ids")
assert isinstance(ids, list) and len(ids) >= 1, ids
assert d["choices"][0]["message"]["role"] == "assistant"
assert d["choices"][0]["message"]["content"] == ",".join(map(str, ids))
u = d["usage"]
assert u["prompt_tokens"] == 5 and u["completion_tokens"] == len(ids) and u["total_tokens"] == 5 + len(ids), u
exp_finish = "length" if len(ids) >= 4 else "stop"
assert d["choices"][0]["finish_reason"] == exp_finish, (d["choices"][0]["finish_reason"], exp_finish)
print(",".join(map(str, ids)))
PY
)" || fail "baseline non-stream JSON invalid"
[ -n "$BASE_IDS" ] || fail "baseline non-stream JSON invalid (empty token list)"
pass "non-stream baseline: tokens=[$BASE_IDS], finish_reason consistent"

# stop sequence (string) on a later greedy token: tokens before stop, finish_reason=stop
python3 - "$DIR/req_stop.json" "$PROMPT_JSON" "$BASE_IDS" <<'PY'
import json, sys
ids = [int(x) for x in sys.argv[3].split(",")]
k = 1 if len(ids) >= 2 else 0
stop_tok = ids[k]
json.dump({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": 4,
           "stop": str(stop_tok), "prompt_ids": json.loads(sys.argv[2])}, open(sys.argv[1], "w"))
open(sys.argv[1] + ".meta", "w").write(json.dumps({"expected": ids[:k], "stop_tok": stop_tok}))
PY
CODE="$(post_chat "$DIR/req_stop.json" "$DIR/stop.hdr" "$DIR/stop.out")"
[ "$CODE" = "200" ] || { cat "$DIR/stop.out" >&2; fail "stop-string HTTP $CODE"; }
python3 - "$DIR/stop.out" "$DIR/req_stop.json.meta" <<'PY' || fail "stop (string) semantics"
import json, sys
meta = json.load(open(sys.argv[2]))
txt = open(sys.argv[1], "r", errors="replace").read()
lines = [ln for ln in txt.splitlines() if ln.strip()]
assert lines and lines[-1].startswith("data: [DONE]")
toks, finish = [], None
for ln in txt.splitlines():
    if not ln.startswith("data: "): continue
    p = ln[6:].strip()
    if p == "[DONE]": continue
    ev = json.loads(p)
    chs = ev.get("choices") or []
    if not chs: continue
    ch = chs[0]
    if ch.get("finish_reason"): finish = ch["finish_reason"]
    if "token_id" in ev: toks.append(int(ev["token_id"]))
    elif (ch.get("delta") or {}).get("content") not in (None, ""):
        toks.append(int(ch["delta"]["content"]))
assert toks == meta["expected"], (toks, meta)
assert finish == "stop", finish
print(f"PASS: stop string '{meta['stop_tok']}' truncates before matched token: emitted {toks}, finish_reason=stop")
PY

# stop sequence (array) form
python3 - "$DIR/req_stop_arr.json" "$PROMPT_JSON" "$BASE_IDS" <<'PY'
import json, sys
ids = [int(x) for x in sys.argv[3].split(",")]
k = 1 if len(ids) >= 2 else 0
stop_tok = ids[k]
json.dump({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": 4,
           "stop": ["__nonexistent_stop_98765__", str(stop_tok)],
           "prompt_ids": json.loads(sys.argv[2])}, open(sys.argv[1], "w"))
open(sys.argv[1] + ".meta", "w").write(json.dumps({"expected": ids[:k], "stop_tok": stop_tok}))
PY
CODE="$(post_chat "$DIR/req_stop_arr.json" "$DIR/stop_arr.hdr" "$DIR/stop_arr.out")"
[ "$CODE" = "200" ] || { cat "$DIR/stop_arr.out" >&2; fail "stop-array HTTP $CODE"; }
python3 - "$DIR/stop_arr.out" "$DIR/req_stop_arr.json.meta" <<'PY' || fail "stop (array) semantics"
import json, sys
meta = json.load(open(sys.argv[2]))
txt = open(sys.argv[1], "r", errors="replace").read()
lines = [ln for ln in txt.splitlines() if ln.strip()]
assert lines and lines[-1].startswith("data: [DONE]")
toks, finish = [], None
for ln in txt.splitlines():
    if not ln.startswith("data: "): continue
    p = ln[6:].strip()
    if p == "[DONE]": continue
    ev = json.loads(p)
    chs = ev.get("choices") or []
    if not chs: continue
    ch = chs[0]
    if ch.get("finish_reason"): finish = ch["finish_reason"]
    if "token_id" in ev: toks.append(int(ev["token_id"]))
    elif (ch.get("delta") or {}).get("content") not in (None, ""):
        toks.append(int(ch["delta"]["content"]))
assert toks == meta["expected"], (toks, meta)
assert finish == "stop", finish
print(f"PASS: stop array truncates before matched token: emitted {toks}, finish_reason=stop")
PY

# max_tokens -> finish_reason=length
python3 - "$DIR/req_len.json" "$PROMPT_JSON" <<'PY'
import json, sys
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 3,
           "prompt_ids": json.loads(sys.argv[2])}, open(sys.argv[1], "w"))
PY
CODE="$(post_chat "$DIR/req_len.json" "$DIR/len.hdr" "$DIR/len.out")"
[ "$CODE" = "200" ] || { cat "$DIR/len.out" >&2; fail "length test HTTP $CODE"; }
python3 - "$DIR/len.out" "$BASE_IDS" <<'PY' || fail "max_tokens finish_reason=length"
import json, sys
d = json.load(open(sys.argv[1]))
base = [int(x) for x in sys.argv[2].split(",")]
ids = d["token_ids"]
assert len(ids) <= 3, ids
if len(ids) == 3:
    assert d["choices"][0]["finish_reason"] == "length", d["choices"][0]
    assert ids == base[:3], (ids, base)
    print("PASS: max_tokens=3 reached -> finish_reason=length (3 tokens, greedy prefix matches baseline)")
else:
    assert d["choices"][0]["finish_reason"] == "stop", d["choices"][0]
    print(f"PASS: max_tokens=3 stopped early by EOS -> finish_reason=stop ({len(ids)} tokens)")
PY

# temperature/top_p accepted (greedy) and deterministic vs baseline
python3 - "$DIR/req_temp.json" "$PROMPT_JSON" <<'PY'
import json, sys
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 3,
           "temperature": 0.7, "top_p": 0.9,
           "prompt_ids": json.loads(sys.argv[2])}, open(sys.argv[1], "w"))
PY
CODE="$(post_chat "$DIR/req_temp.json" "$DIR/temp.hdr" "$DIR/temp.out")"
[ "$CODE" = "200" ] || { cat "$DIR/temp.out" >&2; fail "temperature accepted HTTP $CODE"; }
python3 - "$DIR/temp.out" "$BASE_IDS" <<'PY' || fail "temperature/top_p greedy consistency"
import json, sys
d = json.load(open(sys.argv[1]))
base = [int(x) for x in sys.argv[2].split(",")]
assert d["token_ids"] == base[:len(d["token_ids"])], (d["token_ids"], base)
PY
pass "temperature/top_p accepted and ignored (greedy matches baseline prefix)"

# ===========================================================================
# D) malformed HTTP via raw sockets
# ===========================================================================
python3 - "$SRV_PORT" <<'PY' || fail "malformed HTTP checks"
import json, socket, sys
port = int(sys.argv[1])

def raw(payload, timeout=5.0, read_body=True):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.settimeout(timeout)
    s.sendall(payload)
    buf = b""
    try:
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
            if not read_body and b"\r\n\r\n" in buf:
                break
    except socket.timeout:
        pass
    finally:
        s.close()
    return buf.decode("latin-1", errors="replace")

def status_of(resp):
    line = resp.split("\r\n", 1)[0]
    parts = line.split()
    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1

# 1) oversized declared Content-Length -> 413 immediately (no body sent)
r = raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        b"Content-Length: 999999999\r\n\r\n")
assert status_of(r) == 413, r[:200]
print("PASS: declared Content-Length 999999999 -> HTTP 413 before body read")

# 2) Transfer-Encoding: chunked -> 400/501
r = raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n")
assert status_of(r) in (400, 501), r[:200]
print(f"PASS: Transfer-Encoding chunked -> HTTP {status_of(r)}")

# 3) header count cap -> 431
hdr = b"".join(b"X-H-%d: v\r\n" % i for i in range(150))
r = raw(b"GET /health HTTP/1.1\r\nHost: x\r\n" + hdr + b"\r\n")
assert status_of(r) in (400, 431), r[:200]
print(f"PASS: 150 headers -> HTTP {status_of(r)}")

# 4) huge header line cap -> 431
r = raw(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Big: " + b"A" * 9000 + b"\r\n\r\n")
assert status_of(r) in (400, 431), r[:200]
print(f"PASS: 9KB header line -> HTTP {status_of(r)}")

# 5) bad Content-Length -> 400
r = raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n")
assert status_of(r) == 400, r[:200]
print("PASS: non-numeric Content-Length -> HTTP 400")

def post_json(body):
    body = body.encode()
    resp = raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
               b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    return status_of(resp), resp

# 6) JSON nesting depth cap -> 400
deep = '{"prompt_ids":' + '[' * 100 + '1' + ']' * 100 + '}'
st, resp = post_json(deep)
assert st == 400 and "depth" in resp.lower(), resp[:300]
print("PASS: JSON nesting depth 100 -> HTTP 400 (depth limit)")

# 7) non-finite number -> 400
st, resp = post_json('{"prompt_ids":[760,6511],"max_tokens":1e999}')
assert st == 400 and "non-finite" in resp.lower(), resp[:300]
print("PASS: max_tokens 1e999 (non-finite) -> HTTP 400")

# 8) prompt token id out of range -> 400
st, resp = post_json('{"prompt_ids":[760,999999999],"max_tokens":1}')
assert st == 400 and "out of range" in resp.lower(), resp[:300]
print("PASS: prompt token id >= vocab -> HTTP 400")
PY

# ===========================================================================
# E) abrupt client disconnect aborts generation
# ===========================================================================
python3 - "$SRV_PORT" <<'PY' || fail "client disconnect test"
import json, socket, struct, sys, time
port = int(sys.argv[1])
body = json.dumps({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": 256,
                   "prompt_ids": [760, 6511, 314, 9338, 369]}).encode()
req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
       b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
s = socket.create_connection(("127.0.0.1", port), timeout=60)
s.settimeout(60)
s.sendall(req)
buf = b""
content_chunks = 0
deadline = time.time() + 60
while content_chunks < 1 and time.time() < deadline:
    chunk = s.recv(4096)
    if not chunk:
        break
    buf += chunk
    content_chunks = sum(1 for ln in buf.split(b"\n") if ln.startswith(b"data: ") and b'"content"' in ln)
assert content_chunks >= 1, f"never received SSE content chunks: {buf[-300:]!r}"
# Abort hard with RST (SO_LINGER on, 0 sec) so the server's next send fails immediately.
s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
s.close()
t_close = time.time()
# Next /health must succeed promptly; server is single-threaded so this proves the
# generation loop was aborted instead of running to max_tokens (~256 tokens >> 3s).
health_ok = False
while time.time() - t_close < 6.0:
    try:
        h = socket.create_connection(("127.0.0.1", port), timeout=2)
        h.settimeout(2)
        h.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        r = h.recv(4096)
        h.close()
        if b"200 OK" in r and b'"status":"ok"' in r:
            health_ok = True
            break
    except OSError:
        time.sleep(0.05)
elapsed = time.time() - t_close
assert health_ok, "server did not answer /health after client disconnect"
assert elapsed < 3.0, f"/health took {elapsed:.2f}s after disconnect; generation likely was not aborted"
print(f"PASS: abrupt disconnect mid-SSE -> server /health OK in {elapsed:.2f}s (generation aborted)")
PY

# log must show client_disconnected=1 (poll briefly for flush)
DISC_OK=0
for _ in $(seq 1 50); do
  if grep -q "client_disconnected=1" "$DIR/server.err"; then DISC_OK=1; break; fi
  sleep 0.1
done
[ "$DISC_OK" = "1" ] || { tail -n 10 "$DIR/server.err" >&2 || true; fail "server log missing client_disconnected=1"; }
pass "server log shows client_disconnected=1"
kill -0 "$SRV_PID" 2>/dev/null || fail "server died after abrupt client disconnect"
pass "server still alive after abrupt disconnect"

# server still serves normal requests
CODE="$(curl -s -m 30 -o "$DIR/after_disc.json" -w '%{http_code}' \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"bonsai-2.5-27b","stream":false,"max_tokens":1,"prompt_ids":[760,6511]}' \
  "$BASE/v1/chat/completions")"
[ "$CODE" = "200" ] || fail "post-disconnect request HTTP $CODE"
pass "normal request works after disconnect"

# stop server cleanly before T04 process tests (free the GPU)
kill "$SRV_PID" 2>/dev/null || true
for _ in $(seq 1 20); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.1; done
kill -9 "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
SRV_PID=""

# ===========================================================================
# F) T04 prefix snapshot v2 model fingerprint + tamper rejection
# ===========================================================================
P_LEN=64
S_LEN=8
TOTAL=$((P_LEN + S_LEN))
PREFIX_CSV="$(python3 - "$P_LEN" <<'PY'
import sys
n = int(sys.argv[1])
print(",".join(str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(n)))
PY
)"
FULL_CSV="$(python3 - "$TOTAL" <<'PY'
import sys
n = int(sys.argv[1])
print(",".join(str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(n)))
PY
)"
PFX="$DIR/prefix_v2.bin"
"$BIN" --model "$MODEL" --prompt-ids "$PREFIX_CSV" --max-new 1 --max-seq 256 \
  --save-prefix "$PFX" >"$DIR/save.out" 2>"$DIR/save.err" || { tail -n 10 "$DIR/save.err" >&2 || true; fail "--save-prefix failed"; }
[ -s "$PFX" ] || fail "snapshot not created"
python3 - "$PFX" "$MODEL" <<'PY' || fail "snapshot v2 header invalid"
import struct, sys
h = open(sys.argv[1], "rb").read(104)
assert len(h) == 104, len(h)
magic = h[:8]
ver = struct.unpack_from("<I", h, 8)[0]
fmt = struct.unpack_from("<I", h, 92)[0]
fp = struct.unpack_from("<Q", h, 96)[0]
mmagic = open(sys.argv[2], "rb").read(8)
expect_fmt = 1 if mmagic == b"BQ350001" else (2 if mmagic == b"BQ350002" else 0)
assert magic == b"B2PFX002", magic
assert ver == 2, ver
assert fmt == expect_fmt, (fmt, expect_fmt, mmagic)
assert fp != 0, fp
print(f"PASS: snapshot v2 header magic=B2PFX002 version=2 model_format={fmt} ({mmagic.decode('ascii','replace')}) fingerprint={fp:016x} size={len(open(sys.argv[1],'rb').read())} bytes")
PY

# untampered load must restore
"$BIN" --model "$MODEL" --prompt-ids "$FULL_CSV" --max-new 2 --max-seq 256 \
  --load-prefix "$PFX" >"$DIR/good.out" 2>"$DIR/good.err" || { tail -n 10 "$DIR/good.err" >&2 || true; fail "clean --load-prefix failed"; }
grep -q "PREFIX restored pos=$P_LEN" "$DIR/good.err" || { tail -n 5 "$DIR/good.err" >&2 || true; fail "clean load did not restore prefix"; }
pass "clean --load-prefix restores pos=$P_LEN"

# tamper one fingerprint byte (offset 96) on a copy -> must reject with clear error
TAMPERED="$DIR/prefix_v2_tampered.bin"
cp "$PFX" "$TAMPERED"
python3 - "$TAMPERED" <<'PY'
import sys
p = sys.argv[1]
b = bytearray(open(p, "rb").read())
b[96] ^= 0xFF
open(p, "wb").write(b)
PY
RC_BAD=0
"$BIN" --model "$MODEL" --prompt-ids "$FULL_CSV" --max-new 2 --max-seq 256 \
  --load-prefix "$TAMPERED" >"$DIR/bad.out" 2>"$DIR/bad.err" || RC_BAD=$?
if [ "$RC_BAD" = "0" ]; then
  fail "tampered fingerprint snapshot was accepted (rc=0)"
fi
grep -qi "fingerprint mismatch" "$DIR/bad.err" || { tail -n 10 "$DIR/bad.err" >&2 || true; fail "tampered load missing clear fingerprint mismatch error"; }
pass "tampered snapshot fingerprint byte rejected (rc=$RC_BAD, clear mismatch error)"

# optional cross-format rejection: snapshot from this model loaded with ALT_MODEL (v1<->v2)
if [ -n "${ALT_MODEL:-}" ] && [ -f "${ALT_MODEL:-}" ]; then
  RC_X=0
  "$BIN" --model "$ALT_MODEL" --prompt-ids "$FULL_CSV" --max-new 2 --max-seq 256 \
    --load-prefix "$PFX" >"$DIR/cross.out" 2>"$DIR/cross.err" || RC_X=$?
  if [ "$RC_X" = "0" ]; then
    fail "cross-format snapshot accepted (rc=0) by ALT_MODEL=$ALT_MODEL"
  fi
  grep -qi "model format mismatch" "$DIR/cross.err" || { tail -n 10 "$DIR/cross.err" >&2 || true; fail "cross-format load missing clear model format mismatch error"; }
  pass "cross-format snapshot rejected by ALT_MODEL (rc=$RC_X, model format mismatch)"
else
  echo "[test] ALT_MODEL not set; skipping cross-format snapshot rejection check"
fi

# G) Repeated identical --serve --mtp requests must be bit-deterministic (no state leak)
MTP="${MTP:-$ROOT/models/bonsai-2.5-27b-mtp.bm2}"
if [ -f "$MTP" ]; then
python3 - "$ROOT" "$BIN" "$MODEL" "$MTP" <<'PY' || fail "repeated --serve --mtp determinism"
import json, os, socket, subprocess, sys, time, urllib.request
root, binp, model, mtp = sys.argv[1:5]
prompt = [((i * 1103515245 + 12345) % 50000) + 100 for i in range(128)]
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
proc = subprocess.Popen([binp, "--model", model, "--mtp", mtp, "--draft-k", "0",
                         "--serve", str(port), "--max-seq", "1024", "--max-new", "64"],
                        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
try:
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200: break
        except Exception:
            time.sleep(0.2)
    def req_stream(max_tokens):
        body = json.dumps({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": max_tokens,
                           "prompt_ids": prompt}).encode()
        rq = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        c = socket.create_connection(("127.0.0.1", port), timeout=120); c.settimeout(120)
        c.sendall(rq); buf = b""; raw = b""
        while True:
            ch = c.recv(4096)
            if not ch: break
            raw += ch; buf += ch
            if b"data: [DONE]" in raw: break
        c.close()
        toks = []
        for ln in raw.split(b"\n"):
            ln = ln.strip()
            if ln.startswith(b"data: ") and ln != b"data: [DONE]":
                try: ev = json.loads(ln[6:])
                except Exception: continue
                if ev.get("choices") and "token_id" in ev: toks.append(int(ev["token_id"]))
        return toks
    req_stream(4)  # warmup
    t1 = req_stream(64); t2 = req_stream(64)
    diff = next((i for i, (a, b) in enumerate(zip(t1, t2)) if a != b), None)
    if t1 != t2 or len(t1) != 64:
        print(f"REPEAT-MTP FAIL: len={len(t1)}/{len(t2)} first_diff={diff}")
        print("t1:", ",".join(map(str, t1)))
        print("t2:", ",".join(map(str, t2)))
        sys.exit(1)
    # CLI reference for the same prompt (adaptive MTP)
    csv = ",".join(map(str, prompt))
    p = subprocess.run([binp, "--model", model, "--mtp", mtp, "--draft-k", "0",
                        "--prompt-ids", csv, "--max-new", "64", "--max-seq", "1024"],
                       cwd=root, capture_output=True, text=True, timeout=180)
    cli = [int(x) for x in p.stdout.strip().splitlines()[-1].split(",")] if p.returncode == 0 else []
    if t1 != cli:
        print(f"REPEAT-MTP CLI MISMATCH: server==cli {t1 == cli}")
        print("srv:", ",".join(map(str, t1)))
        print("cli:", ",".join(map(str, cli)))
        sys.exit(1)
    print(f"PASS: repeated --serve --mtp identical tokens ({len(t1)}) and == CLI adaptive MTP")
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill(); proc.wait()
PY
else
  echo "[test] MTP file not found ($MTP); skipping repeated --serve --mtp determinism"
fi

echo "ALL HARDENING TESTS PASSED"
exit 0
