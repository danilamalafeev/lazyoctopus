#!/usr/bin/env bash
# T05 live verification: OpenAI-compatible streaming SSE server over bonsai2_llm.
# Starts `build/bonsai2_llm --model ... --mtp ... --serve <port> --max-seq 2048`
# on a free local port, waits for /health, curls /v1/models and
# /v1/chat/completions (stream:true SSE + non-streaming + messages fallback),
# checks prefix KV/GDN reuse (X-Prefix-Reused: 1) produces bit-identical greedy
# tokens vs a full-prefill baseline of the same prompt, then kills the server.
#
# Exit 0 = PASS, non-zero = FAIL. Requires bash, curl, python3 (stdlib only).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
MTP="${MTP:-$ROOT/models/bonsai-2.5-27b-mtp.bm2}"
MODEL_ID="bonsai-2.5-27b"

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "PASS: $*"; }

[ -x "$BIN" ] || fail "missing binary $BIN (run ./scripts/quiet_build.sh)"
[ -f "$MODEL" ] || fail "missing model $MODEL"

if [ -n "${PORT:-}" ]; then
  SRV_PORT="$PORT"
else
  SRV_PORT="$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
)" || fail "could not pick free port"
fi
BASE="http://127.0.0.1:$SRV_PORT"

DIR="$(mktemp -d "${TMPDIR:-/tmp}/t05_sse.XXXXXX")" || fail "mktemp failed"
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

SRV_ARGS=(--model "$MODEL" --serve "$SRV_PORT" --max-seq 2048 --max-new 64)
if [ -f "$MTP" ]; then
  SRV_ARGS=(--model "$MODEL" --mtp "$MTP" "${SRV_ARGS[@]:2}")
fi

echo "[test] starting: $BIN ${SRV_ARGS[*]}"
"$BIN" "${SRV_ARGS[@]}" >"$DIR/server.out" 2>"$DIR/server.err" &
SRV_PID=$!

# ---- wait for /health ------------------------------------------------------
HEALTH_BODY=""
for _ in $(seq 1 120); do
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

# ---- GET /v1/models --------------------------------------------------------
curl -sf -m 10 "$BASE/v1/models" -o "$DIR/models.json" || fail "/v1/models request failed"
python3 - "$DIR/models.json" "$MODEL_ID" <<'PY' || fail "/v1/models payload invalid"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "list", d
ids = [m.get("id") for m in d.get("data", [])]
assert sys.argv[2] in ids, ids
PY
pass "/v1/models lists $MODEL_ID"

# ---- helpers ---------------------------------------------------------------
parse_sse_tokens() { # $1 = sse file, $2 = request max_tokens -> prints "id,id,..."
  python3 - "$1" "$2" <<'PY'
import json, sys
txt = open(sys.argv[1], "r", errors="replace").read()
max_tokens = int(sys.argv[2])
lines = [ln for ln in txt.splitlines() if ln.strip()]
if not lines or not lines[-1].startswith("data: [DONE]"):
    sys.stderr.write("SSE missing terminating 'data: [DONE]'\n")
    sys.exit(1)
toks, finish, saw_role = [], None, False
for ln in txt.splitlines():
    if not ln.startswith("data: "):
        continue
    payload = ln[6:].strip()
    if payload == "[DONE]":
        continue
    ev = json.loads(payload)
    assert ev.get("object") == "chat.completion.chunk", ev
    choices = ev.get("choices") or []
    if not choices:
        continue  # usage chunk (stream_options)
    ch = choices[0]
    delta = ch.get("delta") or {}
    if delta.get("role") == "assistant":
        saw_role = True
    if ch.get("finish_reason"):
        finish = ch["finish_reason"]
    if "token_id" in ev:
        toks.append(int(ev["token_id"]))
    elif delta.get("content") not in (None, ""):
        toks.append(int(delta["content"]))
if not saw_role:
    sys.stderr.write("SSE missing first delta.role:'assistant' chunk\n")
    sys.exit(4)
expected_finish = "length" if len(toks) >= max_tokens else "stop"
if finish != expected_finish:
    sys.stderr.write(f"SSE finish_reason={finish!r}, expected {expected_finish!r} (tokens={len(toks)}/{max_tokens})\n")
    sys.exit(2)
if not toks:
    sys.stderr.write("SSE produced no tokens\n")
    sys.exit(3)
print(",".join(map(str, toks)))
PY
}

parse_nostream_json() { # $1 = json file, $2 = expected prefix_reused ("true"/"false"), $3 = request max_tokens
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
exp = sys.argv[2] == "true"
max_tokens = int(sys.argv[3])
assert d.get("object") == "chat.completion", d
assert d.get("prefix_reused") is exp, (d.get("prefix_reused"), exp)
ids = d.get("token_ids")
assert isinstance(ids, list) and len(ids) >= 1, ids
content = d["choices"][0]["message"]["content"]
assert content == ",".join(map(str, ids)), (content, ids)
expected_finish = "length" if len(ids) >= max_tokens else "stop"
assert d["choices"][0]["finish_reason"] == expected_finish, (d["choices"][0], expected_finish)
print(",".join(map(str, ids)))
PY
}

post_chat() { # $1 = request json, $2 = hdr out, $3 = body out -> echoes http code
  curl -s -m 180 -D "$2" -o "$3" -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary @"$1" \
    "$BASE/v1/chat/completions"
}

# ---- 1) short prompt streaming SSE ----------------------------------------
python3 - "$DIR/req_short.json" <<'PY'
import json, sys
json.dump({"model": "bonsai-2.5-27b", "stream": True, "max_tokens": 8,
           "prompt_ids": [760, 6511, 314, 9338, 369]}, open(sys.argv[1], "w"))
PY
CODE="$(post_chat "$DIR/req_short.json" "$DIR/short.hdr" "$DIR/short.sse")"
[ "$CODE" = "200" ] || { cat "$DIR/short.sse" >&2; fail "short stream HTTP $CODE"; }
grep -qi '^Content-Type: text/event-stream' "$DIR/short.hdr" || fail "short stream missing SSE Content-Type"
grep -qi '^X-Prefix-Reused: 0' "$DIR/short.hdr" || fail "short stream first request should report X-Prefix-Reused: 0"
SHORT_TOKS="$(parse_sse_tokens "$DIR/short.sse" 8)" || fail "short stream SSE parse failed"
SHORT_N="$(echo "$SHORT_TOKS" | awk -F, '{print NF}')"
[ "$SHORT_N" -ge 1 ] || fail "short stream no tokens"
pass "streaming SSE short prompt: $SHORT_N tokens [$SHORT_TOKS], role chunk + [DONE], finish_reason stop/length consistent"

# ---- 2) deterministic long prompts (daemon generator) for prefix reuse ----
# A = ids[0..127], B = ids[0..255] = A + suffix(128 > 96 -> MPP bm128 on both
# full prefill and suffix prefill), C = divergent single token.
python3 - "$DIR" <<'PY'
import json, os, sys
out = sys.argv[1]
def ids(n):
    return [((i * 1103515245 + 12345) % 50000) + 100 for i in range(n)]
A = ids(128)
B = ids(256)
C = [12345]
B2 = B + [ids(257)[256]]
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 1, "prompt_ids": A}, open(os.path.join(out, "req_A.json"), "w"))
json.dump({"model": "bonsai-2.5-27b", "stream": True,  "max_tokens": 8, "prompt_ids": B}, open(os.path.join(out, "req_B.json"), "w"))
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 1, "prompt_ids": C}, open(os.path.join(out, "req_C.json"), "w"))
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 2, "prompt_ids": B2}, open(os.path.join(out, "req_B2.json"), "w"))
json.dump({"model": "bonsai-2.5-27b", "stream": False, "max_tokens": 2,
           "messages": [{"role": "user", "content": "hello"}]}, open(os.path.join(out, "req_msgs.json"), "w"))
PY

# 2a) prime prefix snapshot with A (full prefill, no reuse)
CODE="$(post_chat "$DIR/req_A.json" "$DIR/A.hdr" "$DIR/A.json")"
[ "$CODE" = "200" ] || { cat "$DIR/A.json" >&2; fail "A request HTTP $CODE"; }
grep -qi '^X-Prefix-Reused: 0' "$DIR/A.hdr" || fail "A should be full prefill (X-Prefix-Reused: 0)"
parse_nostream_json "$DIR/A.json" false 1 >/dev/null || fail "A non-stream JSON invalid"
pass "prime snapshot A (128 tok): full prefill, X-Prefix-Reused: 0"

# 2b) B extends A -> prefix reuse (snapshot A restored, only 128 suffix prefilled)
CODE="$(post_chat "$DIR/req_B.json" "$DIR/B_reuse.hdr" "$DIR/B_reuse.sse")"
[ "$CODE" = "200" ] || { cat "$DIR/B_reuse.sse" >&2; fail "B reuse HTTP $CODE"; }
grep -qi '^Content-Type: text/event-stream' "$DIR/B_reuse.hdr" || fail "B reuse missing SSE Content-Type"
grep -qi '^X-Prefix-Reused: 1' "$DIR/B_reuse.hdr" || fail "B reuse expected X-Prefix-Reused: 1 (got: $(grep -i '^X-Prefix-Reused' "$DIR/B_reuse.hdr" || true))"
TB_REUSE="$(parse_sse_tokens "$DIR/B_reuse.sse" 8)" || fail "B reuse SSE parse failed"
pass "prefix reuse B=A+128 suffix: X-Prefix-Reused: 1, tokens=[$TB_REUSE]"

# 2c) divergent prompt C replaces snapshot (full prefill)
CODE="$(post_chat "$DIR/req_C.json" "$DIR/C.hdr" "$DIR/C.json")"
[ "$CODE" = "200" ] || { cat "$DIR/C.json" >&2; fail "C request HTTP $CODE"; }
grep -qi '^X-Prefix-Reused: 0' "$DIR/C.hdr" || fail "C should be full prefill"
pass "divergent prompt C: full prefill, snapshot replaced"

# 2d) B again -> no prefix match vs C -> full-prefill baseline for B
CODE="$(post_chat "$DIR/req_B.json" "$DIR/B_full.hdr" "$DIR/B_full.sse")"
[ "$CODE" = "200" ] || { cat "$DIR/B_full.sse" >&2; fail "B full baseline HTTP $CODE"; }
grep -qi '^X-Prefix-Reused: 0' "$DIR/B_full.hdr" || fail "B baseline expected X-Prefix-Reused: 0"
TB_FULL="$(parse_sse_tokens "$DIR/B_full.sse" 8)" || fail "B baseline SSE parse failed"
[ "$TB_REUSE" = "$TB_FULL" ] || fail "PARITY MISMATCH reuse=[$TB_REUSE] baseline=[$TB_FULL]"
pass "bit-exact greedy parity: prefix-reuse tokens == full-prefill baseline tokens [$TB_FULL]"

# 2e) non-stream reuse: B2 = B + 1 token extends snapshot B
CODE="$(post_chat "$DIR/req_B2.json" "$DIR/B2.hdr" "$DIR/B2.json")"
[ "$CODE" = "200" ] || { cat "$DIR/B2.json" >&2; fail "B2 non-stream HTTP $CODE"; }
grep -qi '^X-Prefix-Reused: 1' "$DIR/B2.hdr" || fail "B2 expected X-Prefix-Reused: 1"
parse_nostream_json "$DIR/B2.json" true 2 >/dev/null || fail "B2 non-stream reuse JSON invalid"
pass "non-stream chat.completion with reuse (prefix_reused:true, content == token_ids CSV)"

# 2f) messages fallback (deterministic byte->id mapping)
CODE="$(post_chat "$DIR/req_msgs.json" "$DIR/msgs.hdr" "$DIR/msgs.json")"
[ "$CODE" = "200" ] || { cat "$DIR/msgs.json" >&2; fail "messages request HTTP $CODE"; }
parse_nostream_json "$DIR/msgs.json" false 2 >/dev/null || fail "messages fallback JSON invalid"
pass "messages fallback accepted (deterministic UTF-8 byte->token ids 1000+b)"

echo "ALL TESTS PASSED (port $SRV_PORT)"
exit 0
