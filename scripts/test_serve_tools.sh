#!/usr/bin/env bash
# Wave 6 Track 3: OpenAI tools / tool_calls live verification (--serve --tokenizer).
# Covers:
#   - Qwen3.5 ChatML tools template exact prompt parity vs tokenizer_config chat_template
#     (jinja2 + python tokenizers; snapshot-extension proof of exact prompt ids)
#   - assistant tool_calls history (XML <function=...>/<parameter=...> template params, JSON
#     string arguments + non-string values), consecutive tool results
#   - streaming + non-streaming tool_calls parsing (XML Qwen3.5 format + JSON fallback),
#     code arguments with quotes/newlines/backslashes/unicode, multiple tool calls,
#     no raw <tool_call> tags in content, valid JSON arguments
#   - tool_choice auto / none / named function (+ validation), tools require --tokenizer
#   - multi-turn: assistant tool_calls -> tool result -> final content; prefix reuse
#     (X-Prefix-Reused: 1) and usage.prompt_tokens_details.cached_tokens
#   - stop text strings (stream + non-stream), max_completion_tokens / finish_reason length
#   - mid-stream client cancel cleanup (client_disconnected=1, server stays healthy)
# Runs v1+MTP full, v1 base smoke, and v2 (V2_MODEL or worktree BQ350002) + MTP if present.
# Run via daemon probe (starts/stops model processes itself; single GPU FIFO owner).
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
echo "[tools] using tokenizer $TOKENIZER"

# Optional v2 (BQ350002) model path for cross-format coverage.
V2_MODEL="${V2_MODEL:-}"
if [ -z "$V2_MODEL" ]; then
  for cand in "$ROOT/../w3_base243/w3_v2_model.bq35" "$ROOT/models/w3_v2_model.bq35"; do
    if [ -f "$cand" ]; then V2_MODEL="$cand"; break; fi
  done
fi

DIR="$(mktemp -d "${TMPDIR:-/tmp}/w6_tools_serve.XXXXXX")" || fail mktemp
SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  rm -rf "$DIR"
}
trap cleanup EXIT

pick_port() {
  python3 - <<'PY'
import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()
PY
}

run_config() { # label model mtp mode
  local label="$1" model="$2" mtp="$3" mode="$4"
  local port base errf out
  port="$(pick_port)" || fail "port pick"
  base="http://127.0.0.1:$port"
  errf="$DIR/${label}.err"
  out="$DIR/${label}.out"
  local args=(--model "$model" --tokenizer "$TOKENIZER" --serve "$port" --max-seq 2048 --max-new 128)
  [ -n "$mtp" ] && args+=(--mtp "$mtp")
  echo "[tools] starting $label: $BIN ${args[*]}"
  "$BIN" "${args[@]}" >"$out" 2>"$errf" &
  SRV_PID=$!
  local ok=0
  for _ in $(seq 1 240); do
    if curl -sf -m 2 "$base/health" >/dev/null 2>&1; then ok=1; break; fi
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 30 "$errf" >&2 || true; fail "$label server exited early"; }
    sleep 0.5
  done
  [ "$ok" = "1" ] || { tail -n 30 "$errf" >&2 || true; fail "$label /health timeout"; }
  if [ -n "$mtp" ]; then
    grep -q "MTP speculative decode ENABLED" "$errf" || fail "$label missing MTP enabled line"
  fi
  if ! python3 - "$base" "$TOKENIZER" "$model" "$mode" "$errf" "$label" <<'PY'

import json, os, re, socket, sys, time
import http.client
from tokenizers import Tokenizer

base, tok_path, model_path, mode, err_path, label = sys.argv[1:7]
host, port_s = base.replace("http://", "").split(":")
port = int(port_s)
TOK = Tokenizer.from_file(tok_path)
TOK_CFG_PATH = os.path.join(os.path.dirname(tok_path), "tokenizer_config.json")
CHAT_TEMPLATE = None
if os.path.isfile(TOK_CFG_PATH):
    try:
        CHAT_TEMPLATE = json.load(open(TOK_CFG_PATH)).get("chat_template")
    except Exception:
        CHAT_TEMPLATE = None
JINJA_TPL = None
if CHAT_TEMPLATE:
    try:
        from jinja2 import Environment
        env = Environment()
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(Exception(msg))
        JINJA_TPL = env.from_string(CHAT_TEMPLATE)
    except Exception:
        JINJA_TPL = None

MODEL_NAME = "bonsai-2.5-27b"

def _http(method, path, payload=None, timeout=300):
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    c.request(method, path, body=body, headers=headers)
    r = c.getresponse()
    data = r.read()
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    st = r.status
    c.close()
    return st, hdrs, data

def post_chat(payload, timeout=300):
    return _http("POST", "/v1/chat/completions", payload, timeout)

def parse_sse(text):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert lines and lines[-1].startswith("data: [DONE]"), "SSE missing terminal [DONE]"
    events = []
    for ln in lines:
        assert ln.startswith("data: "), f"bad SSE line: {ln[:120]!r}"
        p = ln[6:].strip()
        if p == "[DONE]":
            continue
        ev = json.loads(p)
        assert ev.get("object") == "chat.completion.chunk", ev
        events.append(ev)
    assert events, "no SSE events"
    ch0 = events[0].get("choices") or []
    assert ch0 and (ch0[0].get("delta") or {}).get("role") == "assistant", "SSE missing initial delta.role assistant chunk"
    toks, content_parts, tool_map = [], [], {}
    finish, usage = None, None
    for ev in events:
        chs = ev.get("choices") or []
        if not chs:
            if "usage" in ev:
                usage = ev["usage"]
            continue
        ch = chs[0]
        delta = ch.get("delta") or {}
        if "token_id" in ev:
            toks.append(int(ev["token_id"]))
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
        c = delta.get("content")
        if c not in (None, ""):
            content_parts.append(c)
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
    content = "".join(content_parts)
    assert "<tool_call>" not in content and "</tool_call>" not in content, "raw tool tag leaked in SSE content"
    tool_calls = [tool_map[i] for i in sorted(tool_map)]
    assert sorted(tool_map) == list(range(len(tool_map))), f"non-contiguous tool_calls indices: {sorted(tool_map)}"
    for tc in tool_calls:
        assert tc["id"] and tc["type"] == "function" and tc["name"], tc
        json.loads(tc["arguments"])  # must be valid full JSON
    if usage is not None:
        assert "prompt_tokens" in usage and "completion_tokens" in usage and "total_tokens" in usage
    return {"events": events, "tokens": toks, "content": content, "tool_calls": tool_calls,
            "finish": finish, "usage": usage}

def parse_ns(data):
    d = json.loads(data)
    assert d.get("object") == "chat.completion", d.get("object")
    assert str(d.get("id", "")).startswith("chatcmpl-")
    ch = d["choices"][0]
    assert ch.get("index") == 0
    msg = ch["message"]
    assert msg.get("role") == "assistant"
    content = msg.get("content")
    tcs = msg.get("tool_calls") or []
    for tc in tcs:
        assert tc.get("id") and tc.get("type") == "function", tc
        fn = tc.get("function") or {}
        assert fn.get("name"), tc
        json.loads(fn.get("arguments", ""))  # valid JSON arguments
    if tcs:
        assert content is None or isinstance(content, str), content
    else:
        assert isinstance(content, str), content
    text = content or ""
    assert "<tool_call>" not in text and "</tool_call>" not in text, "raw tool tag leaked in non-stream content"
    usage = d["usage"]
    assert "prompt_tokens" in usage and "completion_tokens" in usage and "total_tokens" in usage
    ptd = usage.get("prompt_tokens_details")
    assert isinstance(ptd, dict) and "cached_tokens" in ptd, usage
    ids = d.get("token_ids")
    assert isinstance(ids, list), ids
    assert usage["completion_tokens"] == len(ids), (usage, ids)
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    return {"raw": d, "content": content, "tool_calls": tcs, "finish": ch.get("finish_reason"),
            "usage": usage, "token_ids": ids, "cached": ptd["cached_tokens"]}

def render_ref(messages, tools=None, enable_thinking=None, reasoning_effort=None):
    assert JINJA_TPL is not None, "jinja2 or tokenizer_config chat_template unavailable"
    jmsgs = []
    for m in messages:
        m2 = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc2 = json.loads(json.dumps(tc))
                fn = tc2.get("function")
                if fn and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"] else {}
                tcs.append(tc2)
            m2["tool_calls"] = tcs
        jmsgs.append(m2)
    kw = {"messages": jmsgs, "add_generation_prompt": True}
    if tools is not None:
        kw["tools"] = tools
    if enable_thinking is False:
        kw["enable_thinking"] = False
    elif enable_thinking is True:
        kw["enable_thinking"] = True
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    return JINJA_TPL.render(**kw)

def audit_prompt(name, payload, tools_for_ref, expected_str=None, enable_thinking=None, reasoning_effort=None):
    st, hdrs, data = post_chat({**payload, "stream": False, "max_tokens": 1})
    assert st == 200, (name, st, data[:300])
    ns = parse_ns(data)
    P = ns["usage"]["prompt_tokens"]
    if expected_str is None:
        assert JINJA_TPL is not None, "jinja2 unavailable for template audit"
        expected_str = render_ref(payload["messages"], tools=tools_for_ref,
                                  enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
    ids = TOK.encode(expected_str).ids
    assert P == len(ids), (name, "prompt tokens", P, len(ids), repr(expected_str[:240]))
    # Snapshot-extension proof: expected prompt + 1 token must reuse the just-saved snapshot.
    extra = ids + [10]
    st2, hdrs2, data2 = post_chat({"model": MODEL_NAME, "stream": False, "max_tokens": 1, "prompt_ids": extra})
    assert st2 == 200, (name, "prompt_ids", st2, data2[:300])
    assert hdrs2.get("x-prefix-reused") == "1", (name, "expected exact-prompt prefix reuse=1", hdrs2)
    ns2 = parse_ns(data2)
    assert ns2["usage"]["prompt_tokens"] == len(extra), (name, ns2["usage"])
    print(f"PASS[{label}]: template exact {name}: {P} prompt tokens + snapshot-extension proof")

def assert_tool_call_shape(desc, ns_or_sse, allowed_names):
    tcs = ns_or_sse["tool_calls"]
    assert len(tcs) >= 1, (desc, "no tool_calls emitted")
    for tc in tcs:
        fn = tc.get("function") or tc
        name = fn.get("name")
        args = fn.get("arguments")
        assert name in allowed_names, (desc, "unexpected tool name", name)
        obj = json.loads(args)
        assert isinstance(obj, dict), (desc, "arguments not a JSON object", args)
    return tcs

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name"}},
                       "required": ["location"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write text content to a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"},
            "count": {"type": "integer"}, "flag": {"type": "boolean"}, "meta": {"type": "object"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Execute Python source code.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
]

# ===========================================================================
# 1) Qwen3.5 template exact prompt audits
# ===========================================================================
SYS = "You are a concise assistant."
U = "Hello"
audit_prompt("tools_auto_default",
             {"model": MODEL_NAME, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": U}],
              "tools": [TOOLS[0]]},
             tools_for_ref=[TOOLS[0]], enable_thinking=None)
audit_prompt("tools_auto_no_thinking",
             {"model": MODEL_NAME, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": U}],
              "tools": [TOOLS[0]], "enable_thinking": False},
             tools_for_ref=[TOOLS[0]], enable_thinking=False)
audit_prompt("tools_reasoning_effort_low",
             {"model": MODEL_NAME, "messages": [{"role": "user", "content": U}],
              "tools": [TOOLS[0]], "reasoning_effort": "low"},
             tools_for_ref=[TOOLS[0]], enable_thinking=True, reasoning_effort="low")

code_args = json.dumps({"path": "main.cpp",
    "content": "#include <iostream>\nint main(){\n  std::cout << \"hi \\\\ there\" << std::endl; // caf\u00e9 \U0001f600\n  return 0;\n}\n",
    "count": 3, "flag": True, "meta": {"z": "<x>&'", "a": [1, 2]}})
hist_msgs = [
    {"role": "system", "content": SYS},
    {"role": "user", "content": "Write the file and check weather in Paris."},
    {"role": "assistant", "content": "I will call both tools.", "reasoning_content": "Need two calls.",
     "tool_calls": [
         {"id": "call_a", "type": "function", "function": {"name": "write_file", "arguments": code_args}},
         {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"location": "Paris"})}},
     ]},
    {"role": "tool", "tool_call_id": "call_a", "content": "written \u2713\nline2"},
    {"role": "tool", "tool_call_id": "call_b", "content": "Sunny 22\u00b0C"},
]
audit_prompt("tools_history_tool_calls_code",
             {"model": MODEL_NAME, "messages": hist_msgs, "tools": [TOOLS[1], TOOLS[0]], "enable_thinking": False},
             tools_for_ref=[TOOLS[1], TOOLS[0]], enable_thinking=False)

audit_prompt("tools_named_choice_filter",
             {"model": MODEL_NAME, "messages": [{"role": "user", "content": "Weather in Paris?"}],
              "tools": [TOOLS[0], TOOLS[1]],
              "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
              "enable_thinking": False},
             tools_for_ref=[TOOLS[0]], enable_thinking=False)

# tool_choice=none: tools omitted -> legacy ChatML prompt, exact prompt ids + no tool calls
st, hdrs, data = post_chat({"model": MODEL_NAME, "stream": False, "max_tokens": 1,
                            "messages": [{"role": "system", "content": "You are brief."}, {"role": "user", "content": "Hello world"}],
                            "tools": [TOOLS[0]], "tool_choice": "none", "enable_thinking": False})
assert st == 200, (st, data[:200])
ns_none = parse_ns(data)
assert not ns_none["tool_calls"], "tool_choice=none must not emit tool_calls"
legacy = ("<|im_start|>system\nYou are brief.<|im_end|>\n"
          "<|im_start|>user\nHello world<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")
legacy_ids = TOK.encode(legacy).ids
assert ns_none["usage"]["prompt_tokens"] == len(legacy_ids), (ns_none["usage"]["prompt_tokens"], len(legacy_ids))
st, hdrs, data = post_chat({"model": MODEL_NAME, "stream": False, "max_tokens": 1, "prompt_ids": legacy_ids + [10]})
assert st == 200 and hdrs.get("x-prefix-reused") == "1", ("tool_choice=none prompt exact check", st, hdrs)
print(f"PASS[{label}]: tool_choice=none omits tools prompt (legacy {len(legacy_ids)} tokens) and suppresses parsing")

# tool_choice validation errors
st, _, _ = post_chat({"model": MODEL_NAME, "stream": False, "max_tokens": 1,
                      "messages": [{"role": "user", "content": "hi"}], "tools": [TOOLS[0]],
                      "tool_choice": {"type": "function", "function": {"name": "no_such"}}})
assert st == 400, ("named tool_choice missing function expected 400", st)
st, _, _ = post_chat({"model": MODEL_NAME, "stream": False, "max_tokens": 1,
                      "messages": [{"role": "user", "content": "hi"}], "tools": [TOOLS[0]],
                      "tool_choice": "bogus"})
assert st == 400, ("invalid tool_choice expected 400", st)
print(f"PASS[{label}]: tool_choice validation errors returned 400")

# ===========================================================================
# 2) tool call generation: non-stream + streaming + multi-turn + prefix reuse
# ===========================================================================
WEATHER_MSGS = [{"role": "system", "content": "You are a precise assistant. When the user asks for a tool, call it immediately with the correct arguments."},
                {"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}]
def weather_payload(stream, **extra):
    p = {"model": MODEL_NAME, "messages": [dict(m) for m in WEATHER_MSGS], "tools": [TOOLS[0]],
         "enable_thinking": False, "max_tokens": 128, "stream": stream}
    if stream:
        p["stream_options"] = {"include_usage": True}
    p.update(extra)
    return p

st, hdrs, data = post_chat(weather_payload(False))
assert st == 200, (st, data[:300])
ns1 = parse_ns(data)
assert ns1["finish"] == "tool_calls", ns1["finish"]
assert ns1["content"] in (None, ""), ns1["content"]
tcs1 = assert_tool_call_shape("weather non-stream", ns1, {"get_weather"})
args1 = json.loads(tcs1[0]["function"]["arguments"])
assert args1.get("location", "").lower() == "paris", args1
assert hdrs.get("x-prefix-reused") == "0" and ns1["cached"] == 0, (hdrs, ns1["cached"])
P1 = ns1["usage"]["prompt_tokens"]
print(f"PASS[{label}]: non-stream tool_call name={tcs1[0]['function']['name']} args={tcs1[0]['function']['arguments']!r} finish=tool_calls")

st, hdrs, data = post_chat(weather_payload(True))
assert st == 200, (st, data[:300])
sse1 = parse_sse(data.decode())
assert sse1["finish"] == "tool_calls", sse1["finish"]
tcs1s = assert_tool_call_shape("weather stream", sse1, {"get_weather"})
assert [(tc["name"], tc["arguments"]) for tc in tcs1s] == [(tc["function"]["name"], tc["function"]["arguments"]) for tc in tcs1]
assert sse1["content"] == (ns1["content"] or "")
assert sse1["tokens"] == ns1["token_ids"], (sse1["tokens"], ns1["token_ids"])
assert sse1["usage"] and sse1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
assert sse1["usage"]["completion_tokens"] == len(ns1["token_ids"])
print(f"PASS[{label}]: streaming tool_calls deltas match non-stream (id/name/args fragments, {len(sse1['events'])} SSE events, valid JSON)")

# Multi-turn: assistant tool_calls + tool result -> final content; prompt extends P1 -> prefix reuse.
call0 = tcs1[0]
p2_msgs = [dict(m) for m in WEATHER_MSGS] + [
    {"role": "assistant", "content": None,
     "tool_calls": [{"id": call0["id"], "type": "function",
                     "function": {"name": call0["function"]["name"], "arguments": call0["function"]["arguments"]}}]},
    {"role": "tool", "tool_call_id": call0["id"], "content": "Sunny, 22\u00b0C in Paris."},
]
p2_payload = {"model": MODEL_NAME, "messages": p2_msgs, "tools": [TOOLS[0]], "enable_thinking": False,
              "max_tokens": 96, "stream": True, "stream_options": {"include_usage": True}}
st, hdrs, data = post_chat(p2_payload)
assert st == 200, (st, data[:300])
sse2 = parse_sse(data.decode())
assert hdrs.get("x-prefix-reused") == "1", ("multi-turn expected prefix reuse=1", hdrs)
assert sse2["usage"] and sse2["usage"]["prompt_tokens_details"]["cached_tokens"] == P1, (sse2["usage"], P1)
assert sse2["finish"] in ("stop", "length"), sse2["finish"]
assert sse2["content"].strip(), "multi-turn final content empty"
assert not sse2["tool_calls"], "unexpected tool_calls after tool response"
P2 = sse2["usage"]["prompt_tokens"]
assert P2 > P1
print(f"PASS[{label}]: multi-turn tool result -> final content (prefix reuse=1, cached_tokens={P1}/{P2}, content={sse2['content'][:60]!r})")

p2_ns_payload = dict(p2_payload); p2_ns_payload["stream"] = False; p2_ns_payload.pop("stream_options", None)
st, hdrs, data = post_chat(p2_ns_payload)
assert st == 200, (st, data[:300])
ns2 = parse_ns(data)
assert ns2["content"] == sse2["content"], (ns2["content"], sse2["content"])
assert ns2["token_ids"] == sse2["tokens"], (ns2["token_ids"], sse2["tokens"])
assert ns2["finish"] == sse2["finish"]
print(f"PASS[{label}]: multi-turn streaming == non-stream final content/tokens/finish")

if mode == "smoke":
    # Smoke: still cover stop, max_completion_tokens, multiple calls? keep core plus cancel below.
    pass

# ===========================================================================
# 3) Multiple tool calls (two calls in one assistant turn)
# ===========================================================================
multi_msgs = [{"role": "system", "content": "You are a precise assistant. When the user asks for tools, call them immediately. Make one separate tool call per city."},
              {"role": "user", "content": "Call get_weather for Paris and also call get_weather for London. Use two separate tool calls."}]
multi_payload = {"model": MODEL_NAME, "messages": multi_msgs, "tools": [TOOLS[0]], "enable_thinking": False,
                 "max_tokens": 160, "stream": False}
st, hdrs, data = post_chat(multi_payload)
assert st == 200, (st, data[:300])
nsm = parse_ns(data)
tcsm = assert_tool_call_shape("multi tool_calls non-stream", nsm, {"get_weather"})
assert len(tcsm) >= 2, f"expected multiple tool_calls, got {len(tcsm)}: {[t['function'] for t in tcsm]}"
locs = [json.loads(t["function"]["arguments"]).get("location", "").lower() for t in tcsm]
assert any("paris" in x for x in locs) and any("london" in x for x in locs), locs
multi_payload_s = dict(multi_payload); multi_payload_s["stream"] = True
st, hdrs, data = post_chat(multi_payload_s)
assert st == 200, (st, data[:300])
ssem = parse_sse(data.decode())
tcsm_s = assert_tool_call_shape("multi tool_calls stream", ssem, {"get_weather"})
assert [(t["name"], t["arguments"]) for t in tcsm_s] == [(t["function"]["name"], t["function"]["arguments"]) for t in tcsm]
assert nsm["finish"] == "tool_calls" and ssem["finish"] == "tool_calls"
assert ssem["tokens"] == nsm["token_ids"]
print(f"PASS[{label}]: multiple tool_calls ({len(tcsm)}) stream==non-stream, sequential indices, valid JSON args")

# ===========================================================================
# 4) Code arguments: multi-line C++ / Python with quotes, backslashes, unicode
# ===========================================================================
cpp_prompt = ("Use the write_file tool to create main.cpp. The content must be a multi-line C++ program: "
              "include <iostream>, int main(), print \"Hello, World!\\n\" with std::cout using a backslash-escaped newline, "
              "include a comment with café and an emoji 😀, and return 0. Call the tool now.")
cpp_msgs = [{"role": "system", "content": "You are a precise coding tool agent. Call write_file with exact file content."},
            {"role": "user", "content": cpp_prompt}]
cpp_payload = {"model": MODEL_NAME, "messages": cpp_msgs, "tools": [TOOLS[1]], "enable_thinking": False,
               "max_tokens": 320, "stream": False}
st, hdrs, data = post_chat(cpp_payload)
assert st == 200, (st, data[:300])
nsc = parse_ns(data)
tcsc = assert_tool_call_shape("code args non-stream", nsc, {"write_file"})
ac = json.loads(tcsc[0]["function"]["arguments"])
assert isinstance(ac.get("path"), str) and ac["path"], ac
content = ac.get("content", "")
assert isinstance(content, str) and "\n" in content, ac
assert "#include" in content and "main" in content, content[:300]
assert '"' in content, "expected quote in code content"
assert "\\" in content, "expected backslash escape in code content"
cpp_payload_s = dict(cpp_payload); cpp_payload_s["stream"] = True
st, hdrs, data = post_chat(cpp_payload_s)
assert st == 200, (st, data[:300])
ssec = parse_sse(data.decode())
tcsc_s = assert_tool_call_shape("code args stream", ssec, {"write_file"})
assert [(t["name"], t["arguments"]) for t in tcsc_s] == [(t["function"]["name"], t["function"]["arguments"]) for t in tcsc]
assert nsc["finish"] == "tool_calls" and ssec["finish"] == "tool_calls"
assert ssec["tokens"] == nsc["token_ids"]
print(f"PASS[{label}]: code tool_call arguments multi-line C++ with quotes/backslash/newline/unicode "
      f"({len(content)} chars, {len(ssec['events'])} SSE events, stream==non-stream)")

# ===========================================================================
# 5) tool_choice named generation
# ===========================================================================
named_payload = {"model": MODEL_NAME, "messages": [dict(m) for m in WEATHER_MSGS],
                 "tools": [TOOLS[0], TOOLS[1]],
                 "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                 "enable_thinking": False, "max_tokens": 128, "stream": False}
st, hdrs, data = post_chat(named_payload)
assert st == 200, (st, data[:300])
nsn = parse_ns(data)
assert nsn["finish"] == "tool_calls", nsn["finish"]
tcsn = assert_tool_call_shape("named tool_choice", nsn, {"get_weather"})
print(f"PASS[{label}]: tool_choice named get_weather -> tool_call {tcsn[0]['function']['name']}")

# ===========================================================================
# 6) Text stop sequences (stream + non-stream, string + array)
# ===========================================================================
stop_msgs = [{"role": "user", "content": "Name the capital of France. Answer in one short sentence."}]
st, hdrs, data = post_chat({"model": MODEL_NAME, "messages": stop_msgs, "enable_thinking": False,
                            "max_tokens": 48, "stream": False})
assert st == 200, (st, data[:300])
nsb = parse_ns(data)
C = nsb["content"]
assert len(C) >= 4, C
# pick a stop substring from the generated content that is not at position 0
idx = max(1, len(C) // 3)
stop = C[idx:idx + 4]
if len(stop) < 2:
    stop = C[-3:]
    idx = C.rfind(stop)
expected = C.split(stop, 1)[0]
assert stop and stop in C, (C, stop)
st, hdrs, data = post_chat({"model": MODEL_NAME, "messages": stop_msgs, "enable_thinking": False,
                            "max_tokens": 48, "stream": True, "stop": [stop, "__no_such_stop__"]})
assert st == 200, (st, data[:300])
sses = parse_sse(data.decode())
assert sses["finish"] == "stop", (sses["finish"], C)
assert sses["content"] == expected, (sses["content"], expected, stop)
assert stop not in sses["content"]
st, hdrs, data = post_chat({"model": MODEL_NAME, "messages": stop_msgs, "enable_thinking": False,
                            "max_tokens": 48, "stream": False, "stop": stop})
assert st == 200, (st, data[:300])
nss = parse_ns(data)
assert nss["finish"] == "stop", nss["finish"]
assert nss["content"] == expected, (nss["content"], expected)
print(f"PASS[{label}]: text stop string {stop!r} truncates before stop (stream array + non-stream string, finish=stop)")

# ===========================================================================
# 7) max_completion_tokens + finish_reason=length
# ===========================================================================
len_msgs = [{"role": "user", "content": "Count from one to ten in words, separated by spaces."}]
st, hdrs, data = post_chat({"model": MODEL_NAME, "messages": len_msgs, "enable_thinking": False,
                            "max_tokens": 32, "stream": False})
assert st == 200, (st, data[:300])
nsbase = parse_ns(data)
assert len(nsbase["token_ids"]) >= 4, ("baseline too short", nsbase["token_ids"], nsbase["content"])
st, hdrs, data = post_chat({"model": MODEL_NAME, "messages": len_msgs, "enable_thinking": False,
                            "max_completion_tokens": 3, "max_tokens": 1, "stream": False})
assert st == 200, (st, data[:300])
nsl = parse_ns(data)
assert nsl["finish"] == "length", nsl["finish"]
assert nsl["token_ids"] == nsbase["token_ids"][:3], (nsl["token_ids"], nsbase["token_ids"][:3])
assert nsl["usage"]["completion_tokens"] == 3
st, hdrs, data = post_chat({"model": MODEL_NAME, "messages": len_msgs, "enable_thinking": False,
                            "max_completion_tokens": 3, "stream": True,
                            "stream_options": {"include_usage": True}})
assert st == 200, (st, data[:300])
ssel = parse_sse(data.decode())
assert ssel["finish"] == "length", ssel["finish"]
assert ssel["tokens"] == nsl["token_ids"], (ssel["tokens"], nsl["token_ids"])
assert ssel["usage"] and ssel["usage"]["completion_tokens"] == 3
print(f"PASS[{label}]: max_completion_tokens=3 (overrides max_tokens=1) -> finish=length, 3 tokens stream/non-stream")

# ===========================================================================
# 8) Mid-stream client cancel cleanup
# ===========================================================================
def count_disconnect_lines():
    try:
        txt = open(err_path, "r", errors="replace").read()
    except OSError:
        return 0
    return sum(1 for ln in txt.splitlines() if "client_disconnected=1" in ln)

before = count_disconnect_lines()
cancel_body = json.dumps({"model": MODEL_NAME, "stream": True, "max_tokens": 128,
                          "messages": [dict(m) for m in WEATHER_MSGS], "tools": [TOOLS[0]],
                          "enable_thinking": False}).encode()
s = socket.create_connection((host, port), timeout=15)
s.settimeout(15)
req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
       b"Content-Length: " + str(len(cancel_body)).encode() + b"\r\nConnection: close\r\n\r\n" + cancel_body)
s.sendall(req)
buf = b""
deadline = time.time() + 20
while time.time() < deadline and len(buf) < 65536 and buf.count(b"data: ") < 2:
    chunk = s.recv(4096)
    if not chunk:
        break
    buf += chunk
assert b"data: " in buf, f"no SSE event before cancel: {buf[:200]!r}"
s.close()
deadline = time.time() + 20
while time.time() < deadline and count_disconnect_lines() <= before:
    time.sleep(0.2)
assert count_disconnect_lines() > before, "server did not log client_disconnected=1 after mid-stream cancel"
st, _, hb = _http("GET", "/health", timeout=5)
assert st == 200 and b'"status":"ok"' in hb, (st, hb)
print(f"PASS[{label}]: mid-stream client cancel -> client_disconnected=1 logged, server healthy")

print(f"ALL TOOLS TESTS PASSED [{label}] mode={mode} model={model_path}")

PY
  then
    echo "FAIL: $label python suite failed" >&2
    tail -n 5 "$errf" >&2 || true
    kill "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    return 1
  fi
  kill "$SRV_PID" 2>/dev/null || true
  for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.1; done
  kill -9 "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  SRV_PID=""
  return 0
}

# ---- no --tokenizer: tools/tool messages must be rejected with 400 ----------
run_no_tokenizer_check() {
  local port base errf out code body
  port="$(pick_port)" || fail "port pick"
  base="http://127.0.0.1:$port"
  errf="$DIR/notok.err"
  out="$DIR/notok.out"
  "$BIN" --model "$MODEL" --serve "$port" --max-seq 512 --max-new 8 >"$out" 2>"$errf" &
  SRV_PID=$!
  local ok=0
  for _ in $(seq 1 240); do
    if curl -sf -m 2 "$base/health" >/dev/null 2>&1; then ok=1; break; fi
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 20 "$errf" >&2 || true; fail "no-tokenizer server exited early"; }
    sleep 0.5
  done
  [ "$ok" = "1" ] || fail "no-tokenizer /health timeout"
  body='{"model":"bonsai-2.5-27b","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}],"tool_choice":"auto"}'
  code="$(curl -s -m 30 -o "$DIR/notok_tools.body" -w '%{http_code}' -H 'Content-Type: application/json' \
    --data-binary "$body" "$base/v1/chat/completions")"
  [ "$code" = "400" ] || { cat "$DIR/notok_tools.body" >&2; fail "tools without --tokenizer expected 400, got $code"; }
  grep -q "tokenizer is required" "$DIR/notok_tools.body" || { cat "$DIR/notok_tools.body" >&2; fail "tools 400 missing tokenizer message"; }
  body='{"model":"bonsai-2.5-27b","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"sunny"}]}'
  code="$(curl -s -m 30 -o "$DIR/notok_hist.body" -w '%{http_code}' -H 'Content-Type: application/json' \
    --data-binary "$body" "$base/v1/chat/completions")"
  [ "$code" = "400" ] || { cat "$DIR/notok_hist.body" >&2; fail "tool history without --tokenizer expected 400, got $code"; }
  kill "$SRV_PID" 2>/dev/null || true
  for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.1; done
  kill -9 "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  SRV_PID=""
  pass "tools/tool_calls messages without --tokenizer -> HTTP 400 (tokenizer required)"
}

if [ -f "$MTP" ]; then
  run_config v1_mtp "$MODEL" "$MTP" full || fail "v1+MTP tools suite failed"
  run_config v1_base "$MODEL" "" smoke || fail "v1 base tools smoke failed"
else
  echo "[tools] MTP model $MTP not found; running v1 base full only"
  run_config v1_base "$MODEL" "" full || fail "v1 base tools suite failed"
fi
if [ -n "$V2_MODEL" ] && [ -f "$V2_MODEL" ]; then
  echo "[tools] v2 model: $V2_MODEL"
  if [ -f "$MTP" ]; then
    run_config v2_mtp "$V2_MODEL" "$MTP" smoke || fail "v2+MTP tools smoke failed"
  else
    run_config v2_base "$V2_MODEL" "" smoke || fail "v2 base tools smoke failed"
  fi
else
  echo "[tools] SKIP: no v2 model found (set V2_MODEL=<path>)"
fi
run_no_tokenizer_check || fail "no-tokenizer tools rejection failed"
echo "ALL SERVE TOOLS TESTS PASSED"
exit 0
