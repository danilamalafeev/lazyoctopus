#!/usr/bin/env bash
# H10c optional zero-dep BPE tokenizer live verification (--tokenizer <tokenizer.json>).
# Verifies --tokenize-text / --detokenize-ids against Python `tokenizers` on a corpus
# and verified ChatML messages -> SSE/non-stream text content with --serve --mtp.
# Requires a local Qwen/Bonsai tokenizer.json (env TOKENIZER=path; auto-detects HF cache).
# Exit 0 = PASS (or SKIP if no tokenizer file and no python tokenizers), non-zero = FAIL.
# Run via daemon probe.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
BIN="${BIN:-$ROOT/build/bonsai2_llm}"
MODEL="${MODEL:-$ROOT/models/bonsai-2.5-27b.bq35}"
MTP="${MTP:-$ROOT/models/bonsai-2.5-27b-mtp.bm2}"
fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "PASS: $*"; }
[ -x "$BIN" ] || fail "missing binary $BIN"

TOKENIZER="${TOKENIZER:-}"
if [ -z "$TOKENIZER" ]; then
  TOKENIZER="$(python3 - <<'PY'
import glob, os
pats = [
  os.path.expanduser("~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B*/snapshots/*/tokenizer.json"),
  os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-*/snapshots/*/tokenizer.json"),
]
for p in pats:
    hits = sorted(glob.glob(p))
    if hits:
        print(hits[0]); break
PY
)"
fi
if [ -z "$TOKENIZER" ] || [ ! -f "$TOKENIZER" ]; then
  echo "SKIP: no local Qwen/Bonsai tokenizer.json found (set TOKENIZER=<path>)"
  exit 0
fi
python3 -c 'import tokenizers' 2>/dev/null || { echo "SKIP: python tokenizers not available"; exit 0; }
echo "[tokenizer] using $TOKENIZER"

DIR="$(mktemp -d "${TMPDIR:-/tmp}/h10c_tok.XXXXXX")" || fail mktemp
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

# ---- 1) encode / decode parity vs Python tokenizers -------------------------
python3 - "$BIN" "$ROOT" "$TOKENIZER" <<'PY' || fail "tokenizer encode/decode parity"
import subprocess, sys
from tokenizers import Tokenizer
binp, root, tpath = sys.argv[1:4]
t = Tokenizer.from_file(tpath)
corpus = [
    "The capital of France is",
    "hello",
    "Hello world",
    "Hi! How are you?",
    "The quick brown fox jumps over the lazy dog.",
    "  multiple   spaces\nnewline\tTab",
    "line1\nline2\r\nline3\n\nline4",
    "I'm sure they're, we've, you'll, he'd, it's, can't, won't",
    "It's a test: don't, isn't it? I'd say so.",
    "Привет мир",
    "Héllo wörld café naïve",
    "e\u0301 combining NFC test",          # decomposed -> NFC
    "中文测试：你好世界",
    "日本語のテスト、カタカナ",
    "emoji 😀🚀 ok",
    "123 + 456 = 579; 3.14159e-10",
    "a  b   c    d",
    "   leading and trailing   ",
    "x\n  y\n    z",
    "!?.,;:()[]{}<>\"'`~@#$%^&*-_=+|\\/",
    "def f(x):\n    return x*x\n",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "foo_bar-baz123 camelCase Uber",
    "\t\ttabs\tand\nspaces ",
    "1 2 3 4 5 6 7 8 9 0",
    "a\r\nb\rc\nd",
    "word\u00a0with\u2003spaces",
]
# strings passed via argv cannot contain NUL; all fine
for s in corpus:
    exp = t.encode(s).ids
    p = subprocess.run([binp, "--tokenizer", tpath, "--tokenize-text", s], cwd=root,
                       capture_output=True, timeout=120)
    if p.returncode != 0:
        sys.stderr.write(f"encode failed rc={p.returncode} for {s!r}: {p.stderr.decode(errors='replace')[-300:]}\n"); sys.exit(1)
    out = p.stdout.decode()
    got = [int(x) for x in out.strip().split(",")] if out.strip() else []
    if got != exp:
        sys.stderr.write(f"ENCODE MISMATCH for {s!r}\n  exp={exp[:40]}\n  got={got[:40]}\n"); sys.exit(2)
    # decode roundtrip through ids (bytes mode: no universal-newline translation)
    csv = ",".join(map(str, exp))
    p2 = subprocess.run([binp, "--tokenizer", tpath, "--detokenize-ids", csv], cwd=root,
                        capture_output=True, timeout=120)
    if p2.returncode != 0:
        sys.stderr.write(f"decode failed rc={p2.returncode}: {p2.stderr.decode(errors='replace')[-300:]}\n"); sys.exit(3)
    ob = p2.stdout
    gotd = ob[:-1].decode("utf-8", errors="replace") if ob.endswith(b"\n") else ob.decode("utf-8", errors="replace")
    expd = t.decode(exp)
    if gotd != expd:
        sys.stderr.write(f"DECODE MISMATCH for {s!r}\n  exp={expd!r}\n  got={gotd!r}\n"); sys.exit(4)
    # also test known single-token decode of every id in a sample
    p3 = subprocess.run([binp, "--tokenizer", tpath, "--detokenize-ids", ",".join(map(str, exp[:10]))], cwd=root,
                        capture_output=True, timeout=120)
    ob3 = p3.stdout
    got3 = ob3[:-1].decode("utf-8", errors="replace") if ob3.endswith(b"\n") else ob3.decode("utf-8", errors="replace")
    if got3 != t.decode(exp[:10]):
        sys.stderr.write(f"DECODE-PREFIX MISMATCH for {s!r}\n"); sys.exit(5)
print(f"PASS: encode/decode parity vs python tokenizers on {len(corpus)} strings")
PY
pass "tokenizer encode/decode matches python tokenizers"

# ---- 2) server: messages -> ChatML tokenization + decoded text output --------
PORT="$(python3 - <<'PY'
import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()
PY
)" || fail "port pick"
BASE="http://127.0.0.1:$PORT"
"$BIN" --model "$MODEL" --mtp "$MTP" --tokenizer "$TOKENIZER" --serve "$PORT" --max-seq 1024 --max-new 8 \
  >"$DIR/srv.out" 2>"$DIR/srv.err" &
SRV_PID=$!
for _ in $(seq 1 240); do
  if curl -sf -m 2 "$BASE/health" >/dev/null 2>&1; then break; fi
  kill -0 "$SRV_PID" 2>/dev/null || { tail -n 20 "$DIR/srv.err" >&2 || true; fail "server exited early"; }
  sleep 0.5
done
curl -sf -m 2 "$BASE/health" >/dev/null || fail "/health timeout"
grep -q "Loaded BPE tokenizer" "$DIR/srv.err" || fail "server log missing tokenizer loaded line"
pass "server started with --tokenizer + --mtp"

cat >"$DIR/req_msg.req" <<'JSON'
{"model":"bonsai-2.5-27b","stream":false,"max_tokens":8,
 "messages":[{"role":"system","content":"You are brief."},{"role":"user","content":"Hello world"}]}
JSON
CODE="$(curl -s -m 180 -D "$DIR/ns.hdr" -o "$DIR/ns.body" -w '%{http_code}' \
  -H 'Content-Type: application/json' --data-binary @"$DIR/req_msg.req" "$BASE/v1/chat/completions")"
[ "$CODE" = "200" ] || { cat "$DIR/ns.body" >&2; fail "messages non-stream HTTP $CODE"; }
cat >"$DIR/req_msg_stream.req" <<'JSON'
{"model":"bonsai-2.5-27b","stream":true,"max_tokens":8,
 "messages":[{"role":"system","content":"You are brief."},{"role":"user","content":"Hello world"}]}
JSON
CODE="$(curl -s -m 180 -D "$DIR/s.hdr" -o "$DIR/s.body" -w '%{http_code}' \
  -H 'Content-Type: application/json' --data-binary @"$DIR/req_msg_stream.req" "$BASE/v1/chat/completions")"
[ "$CODE" = "200" ] || { cat "$DIR/s.body" >&2; fail "messages stream HTTP $CODE"; }

python3 - "$ROOT" "$TOKENIZER" "$DIR/ns.body" "$DIR/s.body" <<'PY' || fail "tokenizer server messages text/usage"
import json, subprocess, sys
from tokenizers import Tokenizer
root, tpath, ns_path, sse_path = sys.argv[1:5]
t = Tokenizer.from_file(tpath)
chat = ("<|im_start|>system\nYou are brief.<|im_end|>\n"
        "<|im_start|>user\nHello world<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n")
exp_prompt_len = len(t.encode(chat).ids)
d = json.load(open(ns_path))
ids = d["token_ids"]
assert d["usage"]["prompt_tokens"] == exp_prompt_len, (d["usage"]["prompt_tokens"], exp_prompt_len)
assert d["usage"]["completion_tokens"] == len(ids)
content = d["choices"][0]["message"]["content"]
exp_text = t.decode(ids)
assert content == exp_text, (repr(content), repr(exp_text))
assert d["choices"][0]["finish_reason"] in ("stop", "length")
# SSE stream: concatenate delta.content == non-stream content, token_id sequence matches
txt = open(sse_path, errors="replace").read()
stream_toks, text_parts = [], []
for ln in txt.splitlines():
    if not ln.startswith("data: "): continue
    p = ln[6:].strip()
    if p == "[DONE]": continue
    ev = json.loads(p)
    chs = ev.get("choices") or []
    if not chs: continue
    ch = chs[0]
    delta = ch.get("delta") or {}
    if "token_id" in ev: stream_toks.append(int(ev["token_id"]))
    if delta.get("content") not in (None, ""): text_parts.append(delta["content"])
assert stream_toks == ids, (stream_toks, ids)
assert "".join(text_parts) == content, (text_parts, content)
print(f"PASS: ChatML prompt tokens={exp_prompt_len}, decoded content={content!r}, SSE text==non-stream")
PY
pass "messages text request: ChatML BPE prompt + decoded text content (SSE & non-stream), usage counts"

# ---- 3) prompt_ids request with tokenizer still returns decoded text + ids ---
cat >"$DIR/req_ids.req" <<'JSON'
{"model":"bonsai-2.5-27b","stream":false,"max_tokens":4,"prompt_ids":[760,6511,314,9338,369]}
JSON
CODE="$(curl -s -m 180 -o "$DIR/ids.body" -w '%{http_code}' \
  -H 'Content-Type: application/json' --data-binary @"$DIR/req_ids.req" "$BASE/v1/chat/completions")"
[ "$CODE" = "200" ] || fail "prompt_ids+tokenizer HTTP $CODE"
python3 - "$TOKENIZER" "$DIR/ids.body" "$TOKENIZER" <<'PY' || fail "prompt_ids decoded text"
import json, sys
from tokenizers import Tokenizer
t = Tokenizer.from_file(sys.argv[1])
d = json.load(open(sys.argv[2]))
ids = d["token_ids"]
assert d["choices"][0]["message"]["content"] == t.decode(ids)
assert len(ids) >= 1
PY
pass "prompt_ids request with --tokenizer: content=decoded text, token_ids preserved"

grep -q "mtp_rounds=" "$DIR/srv.err" || fail "server log missing MTP stats with tokenizer+MTP"
pass "MTP + tokenizer + messages combined path OK"
echo "ALL TOKENIZER TESTS PASSED (port $PORT)"
exit 0
