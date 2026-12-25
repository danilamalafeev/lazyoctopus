#!/usr/bin/env bash
# H10c live verification: --serve + --mtp speculative decode.
# Starts bonsai2_llm with --mtp --serve, checks SSE/non-stream greedy outputs match
# CLI `--mtp --draft-k 0` and CLI base greedy for the same prompt, checks stop/usage
# semantics, and checks MTP prefix reuse (A=128 -> B=A+128) == full-prefill baseline.
# Exit 0 = PASS, non-zero = FAIL. Run via daemon probe (starts/stops model procs).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
MTP="${MTP:-$ROOT/models/bonsai-2.5-27b-mtp.bm2}"
fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "PASS: $*"; }
[ -x "$BIN" ] || fail "missing binary $BIN"
[ -f "$MODEL" ] || fail "missing model $MODEL"
[ -f "$MTP" ] || fail "missing MTP $MTP"

PORT="$(python3 - <<'PY'
import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()
PY
)" || fail "port pick"
BASE="http://127.0.0.1:$PORT"
DIR="$(mktemp -d "${TMPDIR:-/tmp}/h10c_mtp_serve.XXXXXX")" || fail mktemp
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

echo "[H10c] starting server: $BIN --model $MODEL --mtp $MTP --serve $PORT --max-seq 1024 --max-new 32"
"$BIN" --model "$MODEL" --mtp "$MTP" --serve "$PORT" --max-seq 1024 --max-new 32 \
  >"$DIR/server.out" 2>"$DIR/server.err" &
SRV_PID=$!
for _ in $(seq 1 240); do
  if curl -sf -m 2 "$BASE/health" >/dev/null 2>&1; then break; fi
  kill -0 "$SRV_PID" 2>/dev/null || { tail -n 20 "$DIR/server.err" >&2 || true; fail "server exited early"; }
  sleep 0.5
done
curl -sf -m 2 "$BASE/health" >/dev/null || fail "/health timeout"
grep -q "MTP speculative decode ENABLED" "$DIR/server.err" || fail "server log missing MTP enabled line"
pass "server ready with MTP speculative decode"

PROMPT="760,6511,314,9338,369"
MAXT=16
# CLI references (sequential, under daemon probe ownership)
"$BIN" --model "$MODEL" --mtp "$MTP" --draft-k 0 --max-seq 1024 --prompt-ids "$PROMPT" --max-new "$MAXT" \
  >"$DIR/cli_mtp.out" 2>"$DIR/cli_mtp.err" || { tail -n 10 "$DIR/cli_mtp.err" >&2 || true; fail "CLI MTP run failed"; }
CLI_MTP="$(head -n 1 "$DIR/cli_mtp.out" | tr -d '\r\n')"
"$BIN" --model "$MODEL" --max-seq 1024 --prompt-ids "$PROMPT" --max-new "$MAXT" \
  >"$DIR/cli_base.out" 2>"$DIR/cli_base.err" || { tail -n 10 "$DIR/cli_base.err" >&2 || true; fail "CLI base run failed"; }
CLI_BASE="$(head -n 1 "$DIR/cli_base.out" | tr -d '\r\n')"
[ -n "$CLI_MTP" ] || fail "empty CLI MTP output"
[ "$CLI_MTP" = "$CLI_BASE" ] || fail "CLI MTP != CLI base greedy: [$CLI_MTP] vs [$CLI_BASE]"
pass "CLI MTP == CLI base greedy ($MAXT tokens): [$CLI_MTP]"

post_chat() { # req json, hdr, body -> http code
  curl -s -m 180 -D "$1.hdr" -o "$1.body" -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary @"$1.req" "$BASE/v1/chat/completions"
}
req_json() { # path, json
  printf '%s' "$2" >"$1.req"
}
parse_sse() { # file -> prints token csv; exits nonzero on malformed
  python3 - "$1" <<'PY'
import json, sys
txt = open(sys.argv[1], "r", errors="replace").read()
lines = [ln for ln in txt.splitlines() if ln.strip()]
assert lines and lines[-1].startswith("data: [DONE]"), "missing [DONE]"
toks, role, finish = [], False, None
for ln in txt.splitlines():
    if not ln.startswith("data: "): continue
    p = ln[6:].strip()
    if p == "[DONE]": continue
    ev = json.loads(p)
    chs = ev.get("choices") or []
    if not chs: continue
    ch = chs[0]; d = ch.get("delta") or {}
    if d.get("role") == "assistant": role = True
    if ch.get("finish_reason"): finish = ch["finish_reason"]
    if "token_id" in ev: toks.append(int(ev["token_id"]))
    elif d.get("content") not in (None, ""): toks.append(int(d["content"]))
assert role, "missing role chunk"
print(",".join(map(str, toks)))
PY
}

# 1) SSE short prompt == CLI MTP
req_json "$DIR/req_sse" "{\"model\":\"bonsai-2.5-27b\",\"stream\":true,\"max_tokens\":$MAXT,\"prompt_ids\":[$PROMPT]}"
CODE="$(post_chat "$DIR/req_sse")"
[ "$CODE" = "200" ] || { cat "$DIR/req_sse.body" >&2; fail "SSE HTTP $CODE"; }
SSE_TOKS="$(parse_sse "$DIR/req_sse.body")" || fail "SSE parse failed"
[ "$SSE_TOKS" = "$CLI_MTP" ] || fail "SSE MTP tokens != CLI MTP: [$SSE_TOKS] vs [$CLI_MTP]"
pass "SSE (--serve --mtp) tokens == CLI --mtp --draft-k 0 tokens"

# 2) non-stream short == SSE == CLI
req_json "$DIR/req_ns" "{\"model\":\"bonsai-2.5-27b\",\"stream\":false,\"max_tokens\":$MAXT,\"prompt_ids\":[$PROMPT]}"
CODE="$(post_chat "$DIR/req_ns")"
[ "$CODE" = "200" ] || fail "non-stream HTTP $CODE"
NS_TOKS="$(python3 - "$DIR/req_ns.body" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(",".join(map(str, d["token_ids"])))
PY
)" || fail "non-stream parse failed"
[ "$NS_TOKS" = "$SSE_TOKS" ] || fail "non-stream != SSE: [$NS_TOKS] vs [$SSE_TOKS]"
pass "non-stream tokens == SSE tokens"

# 3) stop + usage with MTP: stop before token index k=3
STOP_TOK="$(echo "$CLI_MTP" | awk -F, '{print $4}')"
EXPECT_PREFIX="$(echo "$CLI_MTP" | awk -F, '{print $1","$2","$3}')"
req_json "$DIR/req_stop" "{\"model\":\"bonsai-2.5-27b\",\"stream\":true,\"max_tokens\":$MAXT,\"stream_options\":{\"include_usage\":true},\"stop\":\"$STOP_TOK\",\"prompt_ids\":[$PROMPT]}"
CODE="$(post_chat "$DIR/req_stop")"
[ "$CODE" = "200" ] || fail "stop HTTP $CODE"
STOP_TOKS="$(parse_sse "$DIR/req_stop.body")" || fail "stop SSE parse failed"
[ "$STOP_TOKS" = "$EXPECT_PREFIX" ] || fail "stop truncation mismatch: [$STOP_TOKS] expected [$EXPECT_PREFIX]"
python3 - "$DIR/req_stop.body" "$EXPECT_PREFIX" <<'PY' || fail "stop finish/usage invalid"
import json, sys
txt = open(sys.argv[1]).read()
exp = [int(x) for x in sys.argv[2].split(",")]
finish, usage = None, None
for ln in txt.splitlines():
    if not ln.startswith("data: "): continue
    p = ln[6:].strip()
    if p == "[DONE]": continue
    ev = json.loads(p)
    chs = ev.get("choices") or []
    if not chs:
        if "usage" in ev: usage = ev["usage"]
        continue
    if chs[0].get("finish_reason"): finish = chs[0]["finish_reason"]
assert finish == "stop", finish
assert usage and usage["prompt_tokens"] == 5 and usage["completion_tokens"] == len(exp) and usage["total_tokens"] == 5 + len(exp), usage
PY
pass "MTP SSE stop string + usage (finish_reason=stop) OK"

# 4) prefix reuse with MTP: A=128 primes snapshot, B=A+128 reuses, == full baseline
python3 - "$DIR" <<'PY'
import json, os, sys
out = sys.argv[1]
def ids(n): return [((i * 1103515245 + 12345) % 50000) + 100 for i in range(n)]
A = ids(128); B = ids(256); C = [12345]
json.dump({"model":"bonsai-2.5-27b","stream":False,"max_tokens":1,"prompt_ids":A}, open(os.path.join(out,"req_A.req"),"w"))
json.dump({"model":"bonsai-2.5-27b","stream":True,"max_tokens":8,"prompt_ids":B}, open(os.path.join(out,"req_B.req"),"w"))
json.dump({"model":"bonsai-2.5-27b","stream":False,"max_tokens":1,"prompt_ids":C}, open(os.path.join(out,"req_C.req"),"w"))
json.dump({"model":"bonsai-2.5-27b","stream":False,"max_tokens":8,"prompt_ids":B}, open(os.path.join(out,"req_Bns.req"),"w"))
PY
CODE="$(post_chat "$DIR/req_A")"; [ "$CODE" = "200" ] || fail "A HTTP $CODE"
grep -qi '^X-Prefix-Reused: 0' "$DIR/req_A.hdr" || fail "A should be full prefill"
CODE="$(post_chat "$DIR/req_B")"; [ "$CODE" = "200" ] || fail "B reuse HTTP $CODE"
grep -qi '^X-Prefix-Reused: 1' "$DIR/req_B.hdr" || fail "B expected reuse=1"
B_REUSE="$(parse_sse "$DIR/req_B.body")" || fail "B SSE parse failed"
CODE="$(post_chat "$DIR/req_C")"; [ "$CODE" = "200" ] || fail "C HTTP $CODE"
grep -qi '^X-Prefix-Reused: 0' "$DIR/req_C.hdr" || fail "C should be full prefill"
CODE="$(post_chat "$DIR/req_Bns")"; [ "$CODE" = "200" ] || fail "B full HTTP $CODE"
grep -qi '^X-Prefix-Reused: 0' "$DIR/req_Bns.hdr" || fail "B baseline expected reuse=0"
B_FULL="$(python3 - "$DIR/req_Bns.body" <<'PY'
import json, sys
print(",".join(map(str, json.load(open(sys.argv[1]))["token_ids"])))
PY
)" || fail "B full parse failed"
[ "$B_REUSE" = "$B_FULL" ] || fail "MTP prefix reuse mismatch: reuse=[$B_REUSE] full=[$B_FULL]"
# CLI MTP reference for B (8 tokens)
B_CSV="$(python3 - <<'PY'
print(",".join(str(((i * 1103515245 + 12345) % 50000) + 100) for i in range(256)))
PY
)"
"$BIN" --model "$MODEL" --mtp "$MTP" --draft-k 0 --max-seq 1024 --prompt-ids "$B_CSV" --max-new 8 \
  >"$DIR/cli_B.out" 2>"$DIR/cli_B.err" || { tail -n 10 "$DIR/cli_B.err" >&2 || true; fail "CLI MTP B failed"; }
CLI_B="$(head -n 1 "$DIR/cli_B.out" | tr -d '\r\n')"
[ "$B_FULL" = "$CLI_B" ] || fail "B full-prefill server tokens != CLI MTP: [$B_FULL] vs [$CLI_B]"
pass "MTP prefix reuse A=128 -> B=A+128: reuse==full==CLI MTP tokens [$B_REUSE]"

# 5) server stderr must contain MTP round stats for decoded requests
grep -q "mtp_rounds=" "$DIR/server.err" || fail "server log missing mtp_rounds stats"
pass "server log reports MTP round/accept stats"
echo "ALL SERVE MTP TESTS PASSED (port $PORT)"
exit 0
