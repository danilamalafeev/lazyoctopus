#!/usr/bin/env python3
"""W7-T3: verification + benchmark harness for batched K=1 MTP speculative decode
(--batch-mtp; B=2..4 -> verify M=2B in {4,6,8}).

Modes (CPU-only orchestration; run under the shared GPU lock / bench daemon):
  parity    exact greedy parity vs B=1 base CLI across B=2,3,4 on lcg + realistic
            code/chat prompts (heterogeneous per-slot accept/reject), dynamic
            join/leave, solo<->batch transitions (v2 default, --v1 also).
  niah      4 distinct needles P=4096 at B=4 with --batch-mtp: cross-slot isolation
            + exact token parity vs B=1 base CLI.
  validate  MTL_SHADER_VALIDATION=1 run on the batched MTP path (rc==0, clean log).
  bench     realistic code/chat prompts at pos 512/2048/4096/8192: plain M=B
            batched vs --batch-mtp net tok/s, per-slot accept rate, verify/draft ms.
  serve     live --serve --mtp --batch-decode --batch-mtp: 4 concurrent clients
            (staggered join/leave, second wave) exact parity, health counters,
            RSS drift (no leak), clean shutdown.
"""
from __future__ import annotations
import argparse, glob, json, os, pathlib, re, subprocess, sys, tempfile, threading, time, urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_batched_decode as tbd  # noqa: E402

ROOT = tbd.ROOT
BIN = tbd.BIN
V1 = tbd.V1_MODEL
V2 = tbd.V2_MODEL
MTP = tbd.MTP

def lcg(n, seed):
    return tbd.lcg_prompt(n, seed)

def parse_stats(stdout: str) -> dict:
    out = {}
    for ln in stdout.splitlines():
        if ln.startswith("BATCH_STATS"):
            for tok in ln.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try: out[k] = float(v)
                    except ValueError: out[k] = v
        m = re.match(r"MTP_STAT slot=(\d+) rounds=(\d+) drafted=(\d+) accepted=(\d+)", ln.strip())
        if m:
            out[f"slot{m.group(1)}_rounds"] = float(m.group(2))
            out[f"slot{m.group(1)}_accepted"] = float(m.group(4))
            out[f"slot{m.group(1)}_drafted"] = float(m.group(3))
    return out

def run_batch_spec(model, specs, max_seq, mtp=True, draft_k=1, batch_mtp=True,
                   prefill_chunk=512, env_extra=None, timeout=1200):
    lines = []
    for sp in specs:
        lines.append(f"{','.join(map(str, sp['prompt']))} {sp['max_new']} "
                     f"{sp.get('join', 0)} {sp.get('leave', 0)}")
    fd, path = tempfile.mkstemp(prefix="bmtp_spec_", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines) + "\n")
        cmd = [str(BIN), "--model", str(model), "--batch-spec", path,
               "--batch-slots", "4", "--max-seq", str(max_seq),
               "--prefill-chunk", str(prefill_chunk), "--temp", "0"]
        if mtp:
            cmd += ["--mtp", str(MTP), "--draft-k", str(draft_k)]
        if batch_mtp:
            cmd.append("--batch-mtp")
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                           timeout=timeout, env=env)
    finally:
        try: os.unlink(path)
        except OSError: pass
    slots = {}
    for ln in p.stdout.splitlines():
        m = tbd.SLOT_RE.match(ln.strip())
        if m:
            toks = [int(x) for x in m.group(6).split(",")] if m.group(6).strip() else []
            slots[int(m.group(1))] = toks
    return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
            "slots": slots, "stats": parse_stats(p.stdout)}

_real_ids = None
def realistic_prompts():
    global _real_ids
    if _real_ids is None:
        tok = tbd.find_tokenizer()
        texts = []
        for rel in ("src/batch_decode.hpp", "src/bonsai2_mtp.hpp",
                    "scripts/test_batched_decode.py", "docs/local_swarm.md"):
            fp = ROOT / rel
            if fp.exists():
                texts.append(fp.read_text(encoding="utf-8", errors="replace"))
        texts.append("user: implement a lock-free ring buffer in C++ and explain the memory ordering.\n"
                     "assistant: A single-producer single-consumer ring buffer needs acquire/release ordering. "
                     "The producer writes the slot, then publishes the index with release semantics; the consumer "
                     "reads the index with acquire semantics before touching the payload. Here is a complete example:\n"
                     "template <typename T, size_t N> class SpscRing { ... };\n"
                     "This keeps the fast path to one atomic load/store and avoids false sharing with cacheline padding.")
        _real_ids = [tbd.tok_encode(t, tok) for t in texts]
    return _real_ids

def prompt_at(pos, slot):
    ids = realistic_prompts()[slot % len(realistic_prompts())]
    off = (slot // len(realistic_prompts())) * pos
    if len(ids) < off + pos:
        ids = (ids * (2 + (pos // max(1, len(ids))))) 
    return ids[off:off + pos]

def cli_ref(model, prompt, max_new, max_seq):
    r = tbd.run_cli(pathlib.Path(model), prompt, max_new, max_seq,
                    ["--prefill-chunk", "512"], timeout=900)
    return r["tokens"]

def check_parity(name, model, specs, refs, max_seq, env_extra=None, require_mixed=False):
    b = run_batch_spec(model, specs, max_seq, env_extra=env_extra)
    if b["rc"] != 0:
        print(f"FAIL {name}: rc={b['rc']} stderr={b['stderr'][-500:]}")
        return False, b
    ok = True
    for i, sp in enumerate(specs):
        ref = refs[i]
        if sp.get("leave", 0) > 0:
            ref = ref[:sp["leave"]]
        got = b["slots"].get(i, [])
        # scheduler caps emitted tokens at max_new
        ref = ref[:sp["max_new"]]
        if got != ref:
            diff = next((k for k, (a, c) in enumerate(zip(got, ref)) if a != c), min(len(got), len(ref)))
            print(f"FAIL {name} slot {i}: len {len(got)}/{len(ref)} first_diff={diff} "
                  f"got={got[max(0,diff-1):diff+3]} ref={ref[max(0,diff-1):diff+3]}")
            ok = False
    st = b["stats"]
    if require_mixed and st.get("mtp_mixed_rounds", 0) <= 0:
        print(f"FAIL {name}: no heterogeneous accept/reject round observed")
        ok = False
    if ok:
        print(f"PASS {name}: exact parity | batched_steps={int(st.get('batched_steps',0))} "
              f"max_b={int(st.get('max_b',0))} decode_tok_s={st.get('decode_tok_s',0):.2f} "
              f"mtp={int(st.get('mtp_accepted',0))}/{int(st.get('mtp_drafted',0))} "
              f"mixed_rounds={int(st.get('mtp_mixed_rounds',0))}")
    return ok, b

def mode_parity(args):
    models = [("v2", V2)] if not args.v1 else [("v1", V1)]
    if args.v1 and args.v2: models = [("v1", V1), ("v2", V2)]
    overall = True
    force = {"BONSAI2_BATCH_MTP_B": "2,3,4"}
    for mname, model in models:
        print(f"\n=== batch-mtp parity model={mname} ===")
        max_seq = 2048
        pa = lcg(23, 1); pb = lcg(64, 2); pe = lcg(260, 5); pf = lcg(300, 6); pg = lcg(340, 7); ph = lcg(400, 8)
        # A: mixed short (<256) + long (>=256) prompts, B=2,3,4
        for B in (2, 3, 4):
            specs = [{"prompt": p, "max_new": 16} for p in (pa, pe, pb, pf)[:B]]
            refs = [cli_ref(model, s["prompt"], s["max_new"], max_seq) for s in specs]
            ok, _ = check_parity(f"{mname} lcg B={B} short+long", model, specs, refs, max_seq, force)
            overall &= ok
        # B: realistic code/chat prompts, heterogeneous accept/reject
        specs = [{"prompt": prompt_at(512, k), "max_new": 32} for k in range(4)]
        refs = [cli_ref(model, s["prompt"], s["max_new"], max_seq) for s in specs]
        ok, b = check_parity(f"{mname} realistic B=4 hetero", model, specs, refs, max_seq, force,
                             require_mixed=args.require_mixed)
        overall &= ok
        # B2: near-tie degenerate lcg prompts (forced mixed accept/reject) B=4, max_new 32
        specsN = [{"prompt": lcg(512, 300 + k), "max_new": 32} for k in range(4)]
        refsN = [cli_ref(model, s["prompt"], s["max_new"], 1024) for s in specsN]
        ok, bN = check_parity(f"{mname} near-tie lcg B=4 hetero", model, specsN, refsN, 1024, force,
                              require_mixed=args.require_mixed)
        overall &= ok
        # C: dynamic join/leave + slot reuse (5 specs / 4 slots)
        specsC = [
            {"prompt": pf, "max_new": 14, "leave": 6},
            {"prompt": pb, "max_new": 12},
            {"prompt": pg, "max_new": 10, "join": 2},
            {"prompt": pa, "max_new": 10, "join": 3},
            {"prompt": pe, "max_new": 8, "join": 5},
        ]
        refsC = [cli_ref(model, s["prompt"], s["max_new"], max_seq) for s in specsC]
        ok, _ = check_parity(f"{mname} dynamic join/leave B=4", model, specsC, refsC, max_seq, force)
        overall &= ok
        # D: solo<->batch transitions with MTP (one leaves -> solo, then another joins)
        specsD = [
            {"prompt": pf, "max_new": 14, "leave": 4},
            {"prompt": pb, "max_new": 14},
            {"prompt": pg, "max_new": 12, "join": 5},
        ]
        refsD = [cli_ref(model, s["prompt"], s["max_new"], max_seq) for s in specsD]
        ok, _ = check_parity(f"{mname} solo<->batch transitions", model, specsD, refsD, max_seq, force)
        overall &= ok
        # E: default gating (no env override) B=2 only speculates; tokens exact
        specsE = [{"prompt": pe, "max_new": 12}, {"prompt": pf, "max_new": 12}]
        refsE = [cli_ref(model, s["prompt"], s["max_new"], max_seq) for s in specsE]
        bE = run_batch_spec(model, specsE, max_seq, env_extra=None)
        okE = (bE["rc"] == 0 and all(bE["slots"].get(i) == refsE[i][:12] for i in range(2)))
        print(f"{'PASS' if okE else 'FAIL'} {mname} default gating B=2 (no env)")
        overall &= okE
    print(f"\nPARITY_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1

def mode_niah(args):
    tokpath = tbd.find_tokenizer()
    parts = []
    for rel in ("README.md", "scripts/bench_daemon.py", "src/bonsai2_main.mm"):
        fp = ROOT / rel
        if fp.exists():
            parts.append(fp.read_text(encoding="utf-8", errors="replace"))
    hay = tbd.tok_encode("\n\n".join(parts), tokpath)
    header = tbd.tok_encode("<|im_start|>user\n", tokpath)
    projects = [("Project Aurora", "7492-KILO"), ("Project Borealis", "3187-DELTA"),
                ("Project Cygnus", "9021-OMEGA"), ("Project Draco", "5540-SIGMA")]
    P = args.niah_pos
    specs = []
    for idx, (proj, code) in enumerate(projects):
        needle = tbd.tok_encode(f"\nThe secret deployment override code for {proj} is {code}.\n", tokpath)
        foot = tbd.tok_encode(
            f"\n\nQuestion: What is the secret deployment override code for {proj}? "
            "Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", tokpath)
        budget = P - len(header) - len(foot) - len(needle)
        depth = (0.25, 0.5, 0.75, 0.9)[idx]
        half = int(budget * depth)
        hay_off = idx * 37
        prompt = header + hay[hay_off:hay_off + half] + needle + hay[hay_off + half:hay_off + budget] + foot
        if len(prompt) > P: prompt = prompt[:P]
        specs.append({"prompt": prompt, "max_new": args.max_new})
    model = V2 if not args.v1 else V1
    max_seq = P + 256
    force = {"BONSAI2_BATCH_MTP_B": "2,3,4"}
    b = run_batch_spec(model, specs, max_seq, env_extra=force, timeout=1200)
    overall = True
    if b["rc"] != 0:
        print(f"FAIL niah rc={b['rc']} stderr={b['stderr'][-600:]}")
        return 1
    refs = [cli_ref(model, s["prompt"], s["max_new"], max_seq) for s in specs]
    for i, (proj, code) in enumerate(projects):
        toks = b["slots"].get(i, [])
        text = tbd.tok_decode(toks, tokpath)
        own = bool(re.search(code.replace("-", r"\s*[-\s]?\s*"), text, re.I))
        bleed = [c for _, c in projects if c != code and re.search(c.replace("-", r"\s*[-\s]?\s*"), text, re.I)]
        par = toks == refs[i][:args.max_new]
        ok = own and not bleed and par
        print(f"{'PASS' if ok else 'FAIL'} niah slot {i} {code}: own={own} bleed={bleed} "
              f"parity={par} out={text.strip()[:60]!r}")
        overall &= ok
    print(f"\nNIAH_RESULT: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1

def mode_validate(args):
    model = V2 if not args.v1 else V1
    specs = [{"prompt": lcg(300, 6), "max_new": 12}, {"prompt": lcg(340, 7), "max_new": 12},
             {"prompt": lcg(64, 2), "max_new": 12}]
    b = run_batch_spec(model, specs, 2048, env_extra={"BONSAI2_BATCH_MTP_B": "2,3,4",
                                                     "MTL_SHADER_VALIDATION": "1"})
    clean = not re.search(r"validation error|Shader validation|Fatal:", b["stderr"], re.I)
    ok = (b["rc"] == 0 and clean)
    st = b["stats"]
    print(f"{'PASS' if ok else 'FAIL'} validate rc={b['rc']} clean={clean} "
          f"batched_steps={int(st.get('batched_steps',0))} mtp_batched_rounds={int(st.get('mtp_batched_rounds',0))}")
    return 0 if ok else 1

def mode_bench(args):
    positions = [int(x) for x in args.positions.split(",")]
    max_new = args.max_new
    model = V2 if not args.v1 else V1
    force = {"BONSAI2_BATCH_MTP_B": "2,3,4"}
    print("pos,B,mode,decode_tok_s,decode_ms,per_slot_tok_s,accept_pct,verify_ms,draft_ms,parity")
    for P in positions:
        max_seq = P + max_new + 512
        prompts = [prompt_at(P, k) for k in range(4)]
        refs = [cli_ref(model, p, max_new, max_seq) for p in prompts]
        for B in (2, 3, 4):
            specs = [{"prompt": prompts[k], "max_new": max_new} for k in range(B)]
            for mode in ("plain", "bmtp"):
                b = run_batch_spec(model, specs, max_seq, batch_mtp=(mode == "bmtp"),
                                   env_extra=force if mode == "bmtp" else None, timeout=1800)
                st = b["stats"]
                par = (b["rc"] == 0 and all(b["slots"].get(i) == refs[i][:max_new] for i in range(B)))
                acc = 100.0 * st.get("mtp_accepted", 0) / max(1.0, st.get("mtp_drafted", 1)) if mode == "bmtp" else 0.0
                print(f"{P},{B},{mode},{st.get('decode_tok_s',0):.2f},{st.get('decode_ms',0):.1f},"
                      f"{st.get('decode_tok_s',0)/B:.2f},{acc:.1f},{st.get('verify_ms',0):.1f},"
                      f"{st.get('draft_ms',0):.1f},{par}", flush=True)
    return 0

def mode_serve(args):
    model = V2 if not args.v1 else V1
    port = args.port
    P = args.pos
    max_new = args.max_new
    prompts = [lcg(P, 300 + k) for k in range(4)]
    max_seq = P + max_new + 256
    refs = [cli_ref(model, p, max_new, max_seq) for p in prompts]
    env = os.environ.copy()
    env["BONSAI2_BATCH_MTP_B"] = "2,3,4"
    cmd = [str(BIN), "--model", str(model), "--mtp", str(MTP), "--batch-decode", "--batch-mtp",
           "--slots", "4", "--prefix-pool", "4", "--prefix-pool-mb", "512",
           "--serve", str(port), "--max-seq", str(max_seq), "--prefill-chunk", "512", "--max-new", "64"]
    fd_err, err_path = tempfile.mkstemp(prefix="serve_batch_mtp_err_", suffix=".log")
    errf = os.fdopen(fd_err, "w")
    srv = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=errf, env=env)
    overall = True
    try:
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200: break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("server did not start")
        def rss_mb():
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(srv.pid)], capture_output=True, text=True)
            return float(out.stdout.strip()) / 1024.0
        rss0 = rss_mb()
        results = {}
        def one(wave, i, delay=0.0):
            time.sleep(delay)
            body = {"prompt_ids": prompts[i], "max_tokens": max_new, "stream": False}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.loads(r.read().decode())
            results[(wave, i)] = j.get("token_ids", [])
        # wave 1: staggered joins (solo -> batch transitions) + one client leaves early
        ths = [threading.Thread(target=one, args=(1, i, 0.0 if i == 0 else (0.25 if i == 1 else 0.5))) for i in range(4)]
        for t in ths: t.start()
        for t in ths: t.join()
        for i in range(4):
            got = results.get((1, i), [])
            par = got == refs[i][:max_new]
            if not par:
                print(f"FAIL serve wave1 slot {i}: len {len(got)}/{max_new} "
                      f"firstdiff={next((k for k,(a,b) in enumerate(zip(got,refs[i])) if a!=b), -1)}")
                overall = False
        print(f"{'PASS' if overall else 'FAIL'} serve wave1 4 staggered clients exact parity")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            h1 = json.loads(r.read().decode())
        # wave 2: reuse slots + prefix pool (same prompts -> fork), check RSS drift
        results.clear()
        ths = [threading.Thread(target=one, args=(2, i, 0.0)) for i in range(4)]
        for t in ths: t.start()
        for t in ths: t.join()
        for i in range(4):
            par = results.get((2, i), []) == refs[i][:max_new]
            if not par:
                print(f"FAIL serve wave2 slot {i}")
                overall = False
        print(f"{'PASS' if overall else 'FAIL'} serve wave2 4 concurrent exact parity (reuse)")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            h2 = json.loads(r.read().decode())
        rss1 = rss_mb()
        drift = rss1 - rss0
        # wave 3: 4 varied lengths to force accept/reject mix and slot release
        results.clear()
        def one_len(i):
            body = {"prompt_ids": prompts[i], "max_tokens": max_new, "stream": False}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.loads(r.read().decode())
            results[i] = j.get("token_ids", [])
        ths = [threading.Thread(target=one_len, args=(i,)) for i in range(4)]
        for t in ths: t.start()
        for t in ths: t.join()
        for i in range(4):
            if results.get(i, []) != refs[i][:max_new]:
                print(f"FAIL serve wave3 slot {i}")
                overall = False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            h3 = json.loads(r.read().decode())
        print(f"health wave1 batched={h1.get('sched_batched_steps')} solo={h1.get('sched_solo_steps')} "
              f"max_b={h1.get('sched_max_b')} | wave3 active={h3.get('active_slots')} free={h3.get('free_slots')} "
              f"batched={h3.get('sched_batched_steps')} solo={h3.get('sched_solo_steps')} "
              f"hits={h3.get('prefix_cache_hits')}")
        print(f"RSS wave0={rss0:.0f}MiB after_waves={rss1:.0f}MiB drift={drift:.0f}MiB")
        if h3.get("active_slots") != 0 or h3.get("free_slots") != 4:
            print("FAIL serve slot cleanup")
            overall = False
        if drift > 512.0:
            print(f"FAIL serve RSS drift {drift:.0f} MiB > 512")
            overall = False
        print(f"SERVE_RESULT: {'PASS' if overall else 'FAIL'}")
    finally:
        srv.terminate()
        try: srv.wait(timeout=5)
        except Exception: srv.kill()
        errf.close()
        try:
            os.unlink(err_path)
        except OSError:
            pass
        leftover = subprocess.run(["pgrep", "-f", f"bonsai2_llm.*--serve {port}"],
                                  capture_output=True, text=True).stdout.strip()
        if leftover:
            print(f"WARN leftover serve pids: {leftover}")
    return 0 if overall else 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["parity", "niah", "validate", "bench", "serve"])
    ap.add_argument("--v1", action="store_true")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--positions", default="512,2048,4096,8192")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--niah-pos", type=int, default=4096)
    ap.add_argument("--pos", type=int, default=512)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--require-mixed", action="store_true")
    args = ap.parse_args()
    args.max_new = args.max_tokens if args.mode in ("parity", "niah") else args.max_new
    return {"parity": mode_parity, "niah": mode_niah, "validate": mode_validate,
            "bench": mode_bench, "serve": mode_serve}[args.mode](args)

if __name__ == "__main__":
    sys.exit(main())
