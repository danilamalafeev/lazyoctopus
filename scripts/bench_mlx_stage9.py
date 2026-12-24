#!/usr/bin/env python3
"""T15/T24_mlx_longctx_bench — standalone apples-to-apples benchmark:
Ternary Metal Engine (research/integration `build/bonsai2_llm`) vs Official Apple MLX
(mlx-vlm + PrismML bundled runtime, mlx 0.32.3) on Ternary-Bonsai-2.5-27B.

Stage 9 script extended for Stage 10 (T24_mlx_stage10_resweep): adds pp8192 prefill and
pos8192 base/MTP decode cases plus a `--tag` output namespace (default `stage10`).
`--tag stage9` reproduces the legacy Stage 9 filenames/cases via `--skip-8192`.

No engine/inference code is modified. Python stdlib only (plus PIL for the chart,
invoked from a python that has Pillow). No pip installs.

Usage (orchestrator runs after Wave 2 workers finish, with the GPU daemon idle):
    python3 scripts/bench_mlx_stage9.py --dry-run --tag stage10
    python3 scripts/bench_mlx_stage9.py --repeats 1 --tag stage10
    python3 scripts/bench_mlx_stage9.py --repeats 1 --tag stage10 --skip-8192

Outputs (default .research/, tag default stage10):
    mlx_<tag>_results.json
    mlx_<tag>_results.csv
    mlx_<tag>_summary.md
    mlx_<tag>_comparison.png
(`--tag stage9` -> mlx_stage9_results.json etc., identical to the Stage 9 artifacts)

Measurement definitions (kept identical for both runtimes where possible):
  * Prompt token ids: deterministic formula used by bench_daemon:
        ids[i] = ((i * 1103515245 + 12345) % 50000) + 100
    fed directly as token ids to both engines (MLX receives the exact same id list,
    not a tokenizer round-trip), greedy (temperature = 0).
  * pp512 / pp2048 / pp4096: prompt length P = 512/2048/4096, max_new = 8, max_seq = 6144.
  * pp8192 (Stage 10): P = 8192, max_new = 8, max_seq = 12288 (matches daemon suite bonsai2_pp8192).
  * pos2048 / pos4096 decode: P = 2048/4096, max_new = 32, max_seq = 6144,
    Base and Adaptive MTP (ours: --mtp models/bonsai-2.5-27b-mtp.bm2 --draft-k 0;
    MLX: bundled MTP v2 head, draft_kind="mtp", draft_block_size 2 and 3 -> K=1/K=2).
  * pos8192 (Stage 10) decode: P = 8192, max_new = 32, max_seq = 12288, base + MTP
    (matches daemon suites bonsai2_pos8192_base / bonsai2_pos8192_mtp).
    pp8192/pos8192 can be omitted with --skip-8192; MLX rows for them are recorded
    as status=error with the OOM/timeout message if the run fails (summary/chart stay valid).
  * Ours TTFT = GPU command-buffer time of prefill + lm_head/argmax (stderr "TTFT" line);
    ours decode = GPU & wall tok/s from the same line; load time from "Loaded ... in X s".
  * MLX TTFT = wall time from generation start to first yielded token (MLX has no separate
    GPU timer; includes input prep + single-pass prefill + first token).
    MLX decode = wall time from first to last yielded token, (N-1) tokens.
  * MLX runs single-pass prefill (`prefill_step_size=None`), as in Stage 9; ours uses
    Stage 10 chunked prefill (T19, C=512 for M>512 multiples of 256) + W8A8 MPP (T21).
    (mlx_vlm default chunks at 2048 tokens.)
  * Peak memory: /usr/bin/time -l maximum resident set size for both processes; MLX also
    reports mx.get_peak_memory() / mx.get_active_memory().

Environment quirks handled gracefully (never installing packages):
  * System python (/opt/anaconda3/bin/python3) has mlx 0.32.3, mlx-vlm 0.7.4, transformers,
    Pillow, tokenizers, but no mlx_lm; its scipy 1.13.1 is built for numpy 1.x and raises on
    import under numpy 2.2.6, breaking `import mlx_vlm` via transformers -> sklearn/scipy.
    The worker optionally installs minimal in-process `scipy`/`sklearn` import shims ONLY when
    `import scipy.optimize` fails; those modules are only touched by unrelated transformers
    loss/metric imports, never by the text/MTP inference path. The shim is recorded in results.
  * `runtime.py` imports `mlx_lm.models.qwen3_5`; if the chosen python lacks mlx_lm, the parent
    creates a temp overlay directory symlinking the pure-python `mlx_lm` package from the uv
    tool env (~/.local/share/uv/tools/mlx-lm) and prepends it via PYTHONPATH (no other packages
    are mixed in; mlx 0.32.3 and numpy remain the system ones).
  * The uv tool env python (mlx 0.32.2 + mlx_lm 0.31.3) is probed as a fallback; it lacks
    mlx_vlm/Pillow, and the pack config schema_version=2 is rejected by artifact.load_model,
    so it is reported honestly and not used for fabricated numbers.
  * If MLX cannot execute, MLX rows are marked "unavailable" with a clear diagnostic, ours-side
    numbers are still measured/saved, and the chart shows N/A bars/tables (no fake MLX data).
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import glob
import importlib.machinery
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = pathlib.Path(__file__).resolve()

DEFAULT_MODEL_REL = "models/bonsai-2.5-27b.bq35"
DEFAULT_MTP_REL = "models/bonsai-2.5-27b-mtp.bm2"
MLX_PACK_GLOB = "~/.cache/huggingface/hub/models--prism-ml--Ternary-Bonsai-2.5-27B-mlx-2bit/snapshots/*"
UV_TOOLS_GLOB = "~/.local/share/uv/tools/*/bin/python"
UV_MLX_LM_PY = pathlib.Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"
TIME_BIN = "/usr/bin/time"

SHIM_FLAG = "--import-shim"
MLX_PROBE_MARK = "MLX_PROBE:"
MLX_RESULT_MARK = "MLX_RESULT:"
DRY_RUN_MARK = "DRY_RUN:"

TIMING_RE = re.compile(
    r"TTFT \((\d+) prompt tok\): ([0-9.]+) ms \| Decode \((\d+) tok\): "
    r"([0-9.]+) ms/tok GPU \(([0-9.]+) tok/s\) \| ([0-9.]+) ms/tok wall \(([0-9.]+) tok/s\)"
)
LOAD_RE = re.compile(r"Loaded \d+ Q3\.5 layers \([^)]*\) in ([0-9.]+) s")
MTP_LINE_RE = re.compile(r"^(MTP \([^\n]+)$", re.M)
MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.M)
TOKEN_LINE_RE = re.compile(r"^\s*(\d+(?:,\d+)*)\s*$", re.M)
CSV_LIKE_RE = re.compile(r"^\s*(\d+(?:,\d+)*)\s*$")

CASES = [
    {"case": "pp512", "kind": "prefill", "prompt_len": 512, "max_new": 8, "max_seq": 6144, "modes": ["base"]},
    {"case": "pp2048", "kind": "prefill", "prompt_len": 2048, "max_new": 8, "max_seq": 6144, "modes": ["base"]},
    {"case": "pp4096", "kind": "prefill", "prompt_len": 4096, "max_new": 8, "max_seq": 6144, "modes": ["base"]},
    {"case": "pos2048", "kind": "decode", "prompt_len": 2048, "max_new": 32, "max_seq": 6144, "modes": ["base", "mtp"]},
    {"case": "pos4096", "kind": "decode", "prompt_len": 4096, "max_new": 32, "max_seq": 6144, "modes": ["base", "mtp"]},
    {"case": "pp8192", "kind": "prefill", "prompt_len": 8192, "max_new": 8, "max_seq": 12288, "modes": ["base"]},
    {"case": "pos8192", "kind": "decode", "prompt_len": 8192, "max_new": 32, "max_seq": 12288, "modes": ["base", "mtp"]},
]

CASE_8192 = {"pp8192", "pos8192"}


def select_cases(skip_8192: bool) -> list[dict]:
    return [dict(c) for c in CASES if not (skip_8192 and c["case"] in CASE_8192)]

NOTES = [
    "Prompt ids are the exact bench_daemon deterministic formula fed as token ids to both engines; greedy temp=0.",
    "Ours TTFT is GPU command-buffer time (prefill + lm_head/argmax). MLX TTFT is synced wall time (input prep + single-pass prefill + first token); MLX exposes no separate GPU timer.",
    "MLX warmup: each MLX worker process runs one untimed stream_generate warmup (min(128, P) synthetic prompt tokens, max_new>=4 to cover the requested MTP block size, same mode/block-size path) before timed reps to absorb Metal/JIT compile (~1.35 s first-call bias observed on the first run). Ours compiles shaders during model load before TTFT; no separate warmup needed.",
    "MLX EOS stopping is disabled for the benchmark via a never-stop stopping-criteria callable: HF generation_config eos_token_id is [248046, 248044] and the deterministic prompt's first generated token is 248046, which made MLX stop after 1 token while ours (BQ35 header eos=248044) continues. Both engines are therefore forced to emit exactly max_new greedy tokens; token-prefix parity vs ours is reported (first token matches) and later tokens may diverge after the MLX-EOS token.",
    "Stage 10 engine changes (ours only): T19 chunked prefill (C=512 default for M>512 multiples of 256), T21 OTF ternary->int8 W8A8 MPP prefill (pp512/pp2048/pp4096), T20 MTP prefill tail-only and T25 serve overlap. MLX runtime is unchanged from Stage 9 (mlx_vlm 0.7.4 full-sequence lm_head prefill caveat still applies); prompt ids, untimed warmup and forced-max_new EOS methodology are unchanged for apples-to-apples comparison.",
    "MLX prefill runs single-pass (prefill_step_size=None) as in Stage 9; ours now uses chunked prefill (C=512 for M>512 multiples of 256) + W8A8 MPP. mlx_vlm's default is 2048-token chunked prefill.",
    "Stage 10 adds pp8192 (P=8192, max_new=8, max_seq=12288) and pos8192 base/MTP (P=8192, max_new=32, max_seq=12288), matching daemon suites bonsai2_pp8192 / bonsai2_pos8192_base / bonsai2_pos8192_mtp. MLX single-pass lm_head over 8192 positions adds ~4-8GB logits on top of ~9GB weights + KV; this fits 48GB unified memory if allocator peak stays well below ~35GB. Any MLX OOM/timeout is caught per-row (status=error with the message) and rendered as N/A in summary/chart without failing the run. MLX stream_generate has no max_seq parameter (its KV cache simply grows with prompt_len+max_new = 8200/8224 <= 12288); max_seq is passed only to ours.",
    "MLX MTP uses the bundled PrismML v2 head with fixed draft_block_size 2 (K=1) and 3 (K=2); ours uses --draft-k 0 (adaptive k in {1,2}).",
    "Ours computes the MTP drafter prefill inside TTFT; MLX's first token is yielded before the drafter prefill, which is therefore included in MLX decode time (a small one-time penalty to MLX MTP decode tok/s).",
    "Ours load time is the binary's 'Loaded ... in X s' (weights + optional MTP head); MLX load time is load_vl_model(..., load_processor=False) + optional load_mtp_head (processor/tokenizer build timed separately).",
    "Memory: /usr/bin/time -l max RSS for both processes; MLX also reports mx.get_peak_memory() (MLX allocator peak) and mx.get_active_memory().",
    "MLX environment: system python + optional scipy/sklearn import shim when scipy fails under numpy2 ABI + pure-python mlx_lm overlay from the uv tool env; no packages modified.",
    "System python mlx_vlm is 0.7.4 (runtime requirements.txt pinned 0.6.3); pack config schema_version=2 is accepted by ModelConfig.from_dict and build_processor (validated in probe).",
    "Official MLX path uses mlx_vlm.stream_generate with input_ids; in mlx_vlm 0.7.4 the Qwen3_5 LanguageModel does not slice logits_to_keep, so lm_head is applied over the full prefill hidden sequence, whereas ours computes last-token lm_head only; this is measured as-is for the official runtime and is the main prefill/memory caveat.",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def prompt_ids(n: int) -> list[int]:
    return [((i * 1103515245 + 12345) % 50000) + 100 for i in range(n)]


def prompt_csv(n: int) -> str:
    return ",".join(str(x) for x in prompt_ids(n))


def jnum(x):
    if x is None:
        return None
    if isinstance(x, bool):
        return x
    if isinstance(x, (int,)):
        return int(x)
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def median(vals):
    vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return statistics.median(vals) if vals else None


def safe_div(a, b):
    if a is None or b is None or b == 0:
        return None
    return float(a) / float(b)


def parse_marked_json(text: str, mark: str):
    if not text:
        return None
    found = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(mark):
            payload = s[len(mark):].strip()
            try:
                found = json.loads(payload)
            except Exception:
                # Marker could be preceded by warning text on the same line; retry at marker index.
                idx = line.find("{")
                if idx >= 0:
                    try:
                        found = json.loads(line[idx:])
                    except Exception:
                        pass
    return found


def git_head(repo_root: pathlib.Path) -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10)
        return p.stdout.strip() or None
    except Exception:
        return None


def tail(s: str, n: int = 500) -> str:
    s = (s or "").strip()
    return s[-n:]


def run_capture(cmd: list[str], env: dict | None = None, cwd: str | None = None,
                timeout: float = 1800.0) -> dict:
    """Run a subprocess in its own process group; kill whole group on timeout."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except Exception:
            stdout, stderr = "", ""
        rc = -9
    elapsed = time.perf_counter() - t0
    return {"rc": rc, "stdout": stdout or "", "stderr": stderr or "",
            "elapsed_s": elapsed, "timed_out": timed_out}


def time_wrapped(cmd: list[str]) -> list[str]:
    if os.path.exists(TIME_BIN):
        return [TIME_BIN, "-l"] + cmd
    return cmd


def parse_maxrss(stderr: str) -> int | None:
    m = MAXRSS_RE.findall(stderr or "")
    if not m:
        return None
    try:
        return int(m[-1])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MLX environment discovery (parent side)
# ---------------------------------------------------------------------------

def python_candidates() -> list[str]:
    raw = [
        sys.executable,
        "/opt/anaconda3/bin/python3",
        "/opt/homebrew/bin/python3",
        "/usr/bin/python3",
        shutil.which("python3"),
    ]
    raw.extend(sorted(glob.glob(os.path.expanduser(UV_TOOLS_GLOB))))
    seen, out = set(), []
    for p in raw:
        if not p:
            continue
        try:
            rp = str(pathlib.Path(p).resolve())
        except Exception:
            continue
        if rp in seen or not pathlib.Path(rp).exists():
            continue
        seen.add(rp)
        out.append(rp)
    return out


def discover_mlx_lm_overlay() -> tuple[str | None, str | None]:
    """Find a pure-python mlx_lm package dir and return (site_parent_dir, source_desc)."""
    candidates: list[tuple[str, pathlib.Path]] = []
    # 1) uv tool env python that actually ships mlx_lm
    if UV_MLX_LM_PY.exists():
        try:
            r = run_capture([str(UV_MLX_LM_PY), "-c",
                             "import mlx_lm, pathlib; print(pathlib.Path(mlx_lm.__file__).resolve().parent.parent)"],
                            timeout=20)
            if r["rc"] == 0:
                line = (r["stdout"] or "").strip().splitlines()
                if line:
                    p = pathlib.Path(line[-1])
                    if (p / "mlx_lm").is_dir():
                        candidates.append(("uv-tool:mlx-lm", p))
        except Exception:
            pass
    for pat in ("~/.local/share/uv/tools/*/lib/python*/site-packages", "~/.cache/uv/archive-v0/*"):
        for d in sorted(glob.glob(os.path.expanduser(pat))):
            p = pathlib.Path(d)
            if (p / "mlx_lm").is_dir():
                # skip non-pure-python installs
                if next((p / "mlx_lm").rglob("*.so"), None) is not None:
                    continue
                candidates.append((d, p))
    if not candidates:
        return None, None
    # Prefer uv tool env site-packages (mlx_lm 0.31.3), then uv archives.
    candidates.sort(key=lambda item: (0 if "uv/tools" in item[0] else 1, item[0]))
    for _desc, src in candidates:
        overlay_dir = None
        try:
            overlay_dir = tempfile.mkdtemp(prefix="mlx_stage9_overlay_")
            link = pathlib.Path(overlay_dir) / "mlx_lm"
            try:
                os.symlink(str(src / "mlx_lm"), str(link))
            except OSError:
                shutil.copytree(src / "mlx_lm", link)
            return overlay_dir, str(src / "mlx_lm")
        except Exception:
            if overlay_dir:
                shutil.rmtree(overlay_dir, ignore_errors=True)
            continue
    return None, None


def worker_env(overlay_dir: str | None) -> dict:
    env = os.environ.copy()
    if overlay_dir:
        cur = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = overlay_dir + ((":" + cur) if cur else "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def probe_mlx_candidates(script_path: pathlib.Path, pack: pathlib.Path,
                         overlay_dir: str | None, timeout: float = 90.0) -> list[dict]:
    probes = []
    env = worker_env(overlay_dir)
    runtime_dir = pack / "runtime"
    for py in python_candidates():
        cmd = [py, str(script_path), "--mlx-probe", "--pack", str(pack),
               "--runtime-dir", str(runtime_dir), SHIM_FLAG]
        try:
            r = run_capture(cmd, env=env, cwd=str(REPO_ROOT), timeout=timeout)
            data = parse_marked_json(r["stdout"], MLX_PROBE_MARK)
            if data is None:
                data = {
                    "ok": False,
                    "python": py,
                    "capabilities": {},
                    "error": "probe produced no marker",
                    "rc": r["rc"],
                    "stderr_tail": tail(r["stderr"], 400),
                }
            else:
                data["rc"] = r["rc"]
                data["python"] = py
        except Exception as e:
            data = {"ok": False, "python": py, "capabilities": {},
                    "error": f"{type(e).__name__}: {e}"}
        probes.append(data)
    return probes


def choose_mlx_candidate(probes: list[dict]) -> dict | None:
    with_mtp = [p for p in probes if p.get("capabilities", {}).get("base_vlm")
                and p.get("capabilities", {}).get("mtp")]
    if with_mtp:
        return with_mtp[0]
    with_base = [p for p in probes if p.get("capabilities", {}).get("base_vlm")]
    if with_base:
        return with_base[0]
    return None


def find_mlx_pack(override: str | None) -> pathlib.Path | None:
    if override:
        p = pathlib.Path(override).expanduser().resolve()
        return p if p.exists() else None
    hits = []
    for d in sorted(glob.glob(os.path.expanduser(MLX_PACK_GLOB))):
        p = pathlib.Path(d)
        if (p / "model.safetensors").exists():
            hits.append(p)
    if hits:
        # latest mtime snapshot
        hits.sort(key=lambda p: (p / "model.safetensors").stat().st_mtime, reverse=True)
        return hits[0]
    return None


# ---------------------------------------------------------------------------
# Worker: import shims and MLX probe / generation
# ---------------------------------------------------------------------------

def ensure_import_shims() -> tuple[bool, str | None]:
    """Install minimal scipy/sklearn stubs only if the real scipy cannot import."""
    try:
        import scipy.optimize  # noqa: F401
        return False, None
    except Exception as first_exc:
        diag = f"{type(first_exc).__name__}: {str(first_exc)[:160]}"

    def stub(name: str, pkg: bool = False, attrs: dict | None = None):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=pkg)
        if pkg:
            m.__path__ = []
        for k, v in (attrs or {}).items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    sci = stub("scipy", True)
    stub("scipy.optimize", attrs={"linear_sum_assignment": lambda *a, **k: None})
    stub("scipy.linalg", attrs={"cholesky": None, "issymmetric": None, "LinAlgError": Exception})
    stub("scipy.sparse", attrs={"csr_matrix": object, "issparse": lambda x: False})
    sci.optimize = sys.modules["scipy.optimize"]
    sci.linalg = sys.modules["scipy.linalg"]
    sci.sparse = sys.modules["scipy.sparse"]
    sk = stub("sklearn", True)
    stub("sklearn.metrics", attrs={"roc_curve": lambda *a, **k: None})
    sk.metrics = sys.modules["sklearn.metrics"]
    return True, diag


def _pkg_version(name: str):
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _mlx_lm_version():
    mod = sys.modules.get("mlx_lm")
    if mod is None:
        try:
            import mlx_lm as mod  # noqa: F401
        except Exception:
            mod = None
    if mod is not None and getattr(mod, "__version__", None):
        return getattr(mod, "__version__")
    return _pkg_version("mlx-lm")


def mlx_probe(args) -> int:
    pack = pathlib.Path(args.pack).expanduser().resolve()
    runtime_dir = pathlib.Path(args.runtime_dir) if args.runtime_dir else pack / "runtime"
    sys.path.insert(0, str(runtime_dir))
    res: dict = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "pack": str(pack),
        "runtime_dir": str(runtime_dir),
        "import_shim_requested": bool(args.import_shim),
        "imports": {},
        "errors": {},
        "capabilities": {},
        "ok": False,
    }
    shim_used, shim_diag = (False, None)
    if args.import_shim:
        try:
            shim_used, shim_diag = ensure_import_shims()
        except Exception as e:
            res["errors"]["shim"] = f"{type(e).__name__}: {str(e)[:240]}"
    res["scipy_shim_used"] = shim_used
    if shim_diag:
        res["scipy_shim_reason"] = shim_diag

    def check(key: str, fn):
        try:
            value = fn()
            res["imports"][key] = True
            return value
        except Exception as e:
            res["imports"][key] = False
            c = e
            depth = 0
            while c.__cause__ is not None and depth < 4:
                c = c.__cause__
                depth += 1
            msg = f"{type(e).__name__}: {str(e)[:220]}"
            if c is not e:
                msg += f" | root={type(c).__name__}: {str(c)[:160]}"
            res["errors"][key] = msg
            return None

    try:
        import mlx.core as mx  # noqa: F401
        res["imports"]["mlx"] = True
        res["mlx_version"] = _pkg_version("mlx")
        try:
            res["mlx_default_device"] = str(mx.default_device())
        except Exception:
            pass
    except Exception as e:
        res["imports"]["mlx"] = False
        res["errors"]["mlx"] = f"{type(e).__name__}: {str(e)[:220]}"

    check("mlx_lm.models.qwen3_5",
          lambda: __import__("mlx_lm.models.qwen3_5", fromlist=["TextModel"]))
    check("safetensors", lambda: __import__("safetensors", fromlist=["safe_open"]))
    check("safetensors.safe_open",
          lambda: __import__("safetensors", fromlist=["safe_open"]).safe_open)
    check("tokenizers", lambda: __import__("tokenizers", fromlist=["Tokenizer"]))
    check("transformers", lambda: __import__("transformers", fromlist=["AutoTokenizer"]))
    check("PIL", lambda: __import__("PIL.Image", fromlist=["Image"]))
    check("mlx_vlm", lambda: __import__("mlx_vlm", fromlist=["stream_generate"]))
    check("mlx_vlm.models.qwen3_5",
          lambda: __import__("mlx_vlm.models.qwen3_5", fromlist=["Model", "ModelConfig"]))
    check("mlx_vlm.qwen3_5_mtp",
          lambda: __import__("mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp",
                             fromlist=["Qwen3_5MTPDraftModel"]))
    check("mlx_vlm.stream_generate",
          lambda: __import__("mlx_vlm", fromlist=["stream_generate"]).stream_generate)
    check("runtime", lambda: __import__("runtime", fromlist=["Packed"]))
    check("vision_artifact", lambda: __import__("vision_artifact", fromlist=["load_vl_model"]))
    check("mtp_artifact", lambda: __import__("mtp_artifact", fromlist=["load_mtp_head"]))
    check("artifact", lambda: __import__("artifact", fromlist=["load_model"]))

    res["mlx_lm_version"] = _mlx_lm_version()
    res["mlx_vlm_version"] = _pkg_version("mlx-vlm")
    res["transformers_version"] = _pkg_version("transformers")
    res["numpy_version"] = _pkg_version("numpy")
    res["pillow_version"] = _pkg_version("pillow")

    imp = res["imports"]
    # base_vlm must not depend on MTP availability
    base_vlm = bool(
        imp.get("mlx") and imp.get("mlx_vlm") and imp.get("mlx_vlm.models.qwen3_5")
        and imp.get("mlx_vlm.stream_generate") and imp.get("runtime")
        and imp.get("vision_artifact") and imp.get("transformers")
    )
    mtp = bool(base_vlm and imp.get("mtp_artifact") and imp.get("mlx_vlm.qwen3_5_mtp")
               and imp.get("safetensors.safe_open"))
    base_text_uv = bool(imp.get("mlx_lm.models.qwen3_5") and imp.get("tokenizers")
                        and imp.get("artifact") and imp.get("mlx"))
    res["capabilities"] = {
        "base_vlm": base_vlm,
        "mtp": mtp,
        "base_text_uv_fallback": base_text_uv,
    }
    res["ok"] = bool(base_vlm)
    print(MLX_PROBE_MARK + " " + json.dumps(res, separators=(",", ":"), default=str), flush=True)
    return 0


class _NeverStopStoppingCriteria:
    """Callable stopping criteria that never stops (benchmark forces max_tokens)."""
    eos_token_ids: list = []

    def __call__(self, token):
        return False

    def reset(self, *a, **k):
        return None

    def add_eos_token_ids(self, *a, **k):
        return None


_DummyStoppingCriteria = _NeverStopStoppingCriteria


class _DummyTokenizer:
    def __init__(self):
        self.stopping_criteria = _DummyStoppingCriteria()
        self.thinking_budget_criteria = None
        self.all_special_ids = []
        self.eos_token = None
        self.pad_token = None
        self.eos_token_id = None


class _DummyDetokenizer:
    def __init__(self):
        self.text = ""
        self.last_segment = ""

    def reset(self):
        self.text = ""
        self.last_segment = ""

    def add_token(self, *a, **k):
        return None

    def finalize(self):
        return None


class _DummyProcessor:
    def __init__(self):
        self.tokenizer = _DummyTokenizer()
        self.detokenizer = _DummyDetokenizer()
        self.stopping_criteria = self.tokenizer.stopping_criteria


def _maxrss_self() -> int | None:
    try:
        import resource
        v = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return v if sys.platform == "darwin" else v * 1024
    except Exception:
        return None


def mlx_worker(args) -> int:
    pack = pathlib.Path(args.pack).expanduser().resolve()
    runtime_dir = pathlib.Path(args.runtime_dir) if args.runtime_dir else pack / "runtime"
    sys.path.insert(0, str(runtime_dir))

    result: dict = {
        "status": "error",
        "error": None,
        "error_type": None,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "pack": str(pack),
        "case_id": args.case_id,
        "mode": args.mode,
        "draft_block_size": args.draft_block_size if args.mode == "mtp" else None,
        "prompt_len": args.prompt_len,
        "max_new": args.max_new,
        "temperature": 0.0,
        "prefill_step_size": None,
        "scipy_shim_used": False,
        "processor_fallback": False,
        "tokens": [],
        "mlx_peak_memory_bytes": None,
        "mx_active_memory_bytes": None,
        "max_rss_bytes": None,
        "warmup_s": None,
        "warmup_prompt_len": None,
        "warmup_max_new": None,
        "warmup_tokens": None,
        "warmup_finish_reason": None,
        "warmup_error": None,
        "eos_stopping_disabled": True,
        "original_eos_ids": None,
    }

    try:
        if args.import_shim:
            shim_used, shim_diag = ensure_import_shims()
            result["scipy_shim_used"] = shim_used
            if shim_diag:
                result["scipy_shim_reason"] = shim_diag

        import mlx.core as mx
        result["mlx_version"] = _pkg_version("mlx")
        result["mlx_lm_version"] = _mlx_lm_version()
        result["mlx_vlm_version"] = _pkg_version("mlx-vlm")
        result["numpy_version"] = _pkg_version("numpy")
        result["transformers_version"] = _pkg_version("transformers")
        result["pillow_version"] = _pkg_version("pillow")

        from vision_artifact import load_vl_model, build_processor
        result["mlx_lm_version"] = _mlx_lm_version()

        t0 = time.perf_counter()
        model, _, _config = load_vl_model(pack, load_processor=False)
        weights_load_s = time.perf_counter() - t0
        result["weights_load_s"] = weights_load_s
        result["mlx_peak_memory_after_load_bytes"] = int(mx.get_peak_memory())

        draft = None
        mtp_load_s = 0.0
        if args.mode == "mtp":
            from mtp_artifact import load_mtp_head
            sidecar = pack / "mtp" / "mtp-v2-head.safetensors"
            if not sidecar.exists():
                raise FileNotFoundError(f"Missing MTP sidecar: {sidecar}")
            t1 = time.perf_counter()
            draft = load_mtp_head(model, str(sidecar))
            mtp_load_s = time.perf_counter() - t1
        result["mtp_load_s"] = mtp_load_s
        result["load_s"] = weights_load_s + mtp_load_s

        proc_s = 0.0
        try:
            t2 = time.perf_counter()
            processor = build_processor(pack)
            proc_s = time.perf_counter() - t2
        except Exception as proc_exc:
            result["processor_fallback"] = True
            result["processor_error"] = f"{type(proc_exc).__name__}: {str(proc_exc)[:300]}"
            processor = _DummyProcessor()
        result["processor_build_s"] = proc_s

        # Record original HF eos ids, then disable EOS stopping: the deterministic prompt's
        # first generated token is 248046 (one of the HF eos ids), while ours continues to
        # max_new; forcing max_tokens makes decode timing comparable.
        raw_eos = getattr(model.config, "eos_token_id", None)
        try:
            if isinstance(raw_eos, (list, tuple)):
                result["original_eos_ids"] = [int(x) for x in raw_eos]
            elif isinstance(raw_eos, int):
                result["original_eos_ids"] = [int(raw_eos)]
            else:
                result["original_eos_ids"] = raw_eos if raw_eos is None else str(raw_eos)
        except Exception:
            result["original_eos_ids"] = str(raw_eos)
        never_stop = _NeverStopStoppingCriteria()
        try:
            processor.tokenizer.stopping_criteria = never_stop
        except Exception:
            try:
                setattr(processor.tokenizer, "stopping_criteria", never_stop)
            except Exception:
                pass
        try:
            processor.stopping_criteria = never_stop
        except Exception:
            pass
        result["eos_stopping_disabled"] = True

        from mlx_vlm import stream_generate

        def _gen_kwargs_for(length: int, max_new: int) -> dict:
            kw = {
                "input_ids": mx.array([prompt_ids(length)], dtype=mx.int32),
                "max_tokens": int(max_new),
                "temperature": 0.0,
                "prefill_step_size": None,
                "verbose": False,
            }
            if args.mode == "mtp":
                if args.draft_block_size is not None:
                    kw["draft_block_size"] = int(args.draft_block_size)
                kw["draft_model"] = draft
                kw["draft_kind"] = "mtp"
            return kw

        # Untimed warmup to absorb Metal/JIT compile before timed reps (once per worker process).
        warmup_prompt_len = min(128, max(16, int(args.prompt_len)))
        warmup_max_new = 4
        if args.mode == "mtp":
            warmup_max_new = max(4, int(args.draft_block_size or 3) + 1)
        warmup_t0 = time.perf_counter()
        warm_tokens: list[int] = []
        warm_finish = None
        try:
            for resp in stream_generate(model, processor, "",
                                        **_gen_kwargs_for(warmup_prompt_len, warmup_max_new)):
                if getattr(resp, "finish_reason", None) is None:
                    tk = getattr(resp, "token", None)
                    if tk is not None:
                        warm_tokens.append(int(tk.item()) if hasattr(tk, "item") else int(tk))
                else:
                    warm_finish = getattr(resp, "finish_reason", None)
            try:
                mx.synchronize()
            except Exception:
                pass
            result["warmup_s"] = time.perf_counter() - warmup_t0
            result["warmup_prompt_len"] = warmup_prompt_len
            result["warmup_max_new"] = warmup_max_new
            result["warmup_tokens"] = len(warm_tokens)
            result["warmup_finish_reason"] = warm_finish
        except Exception as warm_exc:
            result["warmup_s"] = time.perf_counter() - warmup_t0
            result["warmup_prompt_len"] = warmup_prompt_len
            result["warmup_max_new"] = warmup_max_new
            result["warmup_error"] = f"{type(warm_exc).__name__}: {str(warm_exc)[:300]}"

        # Reset drafter round stats so timed MTP stats only reflect the timed generation.
        if args.mode == "mtp" and draft is not None:
            for attr in ("accept_lens", "draft_lens"):
                try:
                    setattr(draft, attr, [])
                except Exception:
                    pass

        gen_kwargs = _gen_kwargs_for(args.prompt_len, args.max_new)

        t_start = time.perf_counter()
        first_ts = None
        last_ts = None
        stream_tokens: list[int] = []
        stream_ts: list[float] = []
        final = None
        for resp in stream_generate(model, processor, "", **gen_kwargs):
            now = time.perf_counter()
            finish = getattr(resp, "finish_reason", None)
            if finish is None:
                if first_ts is None:
                    first_ts = now
                tk = getattr(resp, "token", None)
                if tk is not None:
                    stream_tokens.append(int(tk.item()) if hasattr(tk, "item") else int(tk))
                stream_ts.append(now)
            else:
                final = resp
                last_ts = now

        tokens = []
        if final is not None:
            tids = getattr(final, "token_ids", None)
            if tids:
                tokens = [int(t.item()) if hasattr(t, "item") else int(t) for t in tids]
        if not tokens:
            tokens = list(stream_tokens)

        if first_ts is None:
            first_ts = last_ts if last_ts is not None else time.perf_counter()

        now_end = time.perf_counter()
        ttft_s = max(0.0, first_ts - t_start)
        n_tokens = len(tokens)
        decode_tokens = max(0, n_tokens - 1)
        decode_s = None
        if len(stream_ts) >= 2:
            decode_s = max(0.0, stream_ts[-1] - stream_ts[0])
        elif first_ts is not None and last_ts is not None:
            decode_s = max(0.0, last_ts - first_ts)
        decode_tok_s = None
        if decode_s is not None and decode_s > 0 and decode_tokens > 0:
            decode_tok_s = decode_tokens / decode_s

        result.update({
            "status": "ok",
            "ttft_ms": ttft_s * 1000.0,
            "prefill_tok_s": (args.prompt_len * 1000.0 / (ttft_s * 1000.0)) if ttft_s > 0 else None,
            "decode_tokens": decode_tokens,
            "decode_s": decode_s,
            "decode_tok_s": decode_tok_s,
            "decode_wall_tok_s": decode_tok_s,
            "tokens": tokens,
            "token_count": n_tokens,
            "stream_yields": len(stream_ts),
            "total_gen_wall_s": now_end - t_start,
            "finish_reason": getattr(final, "finish_reason", None) if final is not None else None,
            "prompt_tokens_reported": getattr(final, "prompt_tokens", None) if final is not None else None,
            "generation_tokens_reported": getattr(final, "generation_tokens", None) if final is not None else None,
            "prompt_tps_reported": jnum(getattr(final, "prompt_tps", None)) if final is not None else None,
            "generation_tps_reported": jnum(getattr(final, "generation_tps", None)) if final is not None else None,
            "first_token": tokens[0] if tokens else None,
            "last_token": tokens[-1] if tokens else None,
        })

        if args.mode == "mtp" and draft is not None:
            acc = list(getattr(draft, "accept_lens", []) or [])
            dr = list(getattr(draft, "draft_lens", []) or [])
            result["draft_stats"] = {
                "rounds": len(acc),
                "accepted_drafts": int(sum(acc)) if acc else 0,
                "drafted": int(sum(dr)) if dr else None,
                "mean_accept_per_round": (float(sum(acc)) / len(acc)) if acc else None,
            }

        try:
            result["mlx_peak_memory_bytes"] = int(mx.get_peak_memory())
            result["mx_active_memory_bytes"] = int(mx.get_active_memory())
        except Exception:
            pass
    except Exception as e:
        c = e
        depth = 0
        while c.__cause__ is not None and depth < 4:
            c = c.__cause__
            depth += 1
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        result["error_type"] = type(e).__name__
        if c is not e:
            result["error_root"] = f"{type(c).__name__}: {str(c)[:300]}"
        result["traceback_tail"] = tail(traceback.format_exc(), 600)

    result["max_rss_bytes"] = _maxrss_self()
    print(MLX_RESULT_MARK + " " + json.dumps(result, separators=(",", ":"), default=str), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Parent runners
# ---------------------------------------------------------------------------

def ours_command(ours_bin: pathlib.Path, model: pathlib.Path, mtp: pathlib.Path,
                 case: dict, mode: str) -> list[str]:
    cmd = [
        str(ours_bin),
        "--model", str(model),
        "--prompt-ids", prompt_csv(case["prompt_len"]),
        "--max-new", str(case["max_new"]),
        "--max-seq", str(case["max_seq"]),
    ]
    if mode == "mtp":
        cmd += ["--mtp", str(mtp), "--draft-k", "0"]
    return cmd


def display_cmd(cmd: list[str], max_len: int = 220) -> str:
    out = []
    for i, a in enumerate(cmd):
        if i > 0 and cmd[i - 1] == "--prompt-ids" and len(a) > 60:
            n = a.count(",") + 1
            out.append(f"<{n} ids: {a[:25]}...>")
        else:
            out.append(a)
    s = " ".join(out)
    return s if len(s) <= max_len else s[:max_len - 3] + "..."


def base_row(runtime: str, backend: str, case: dict, mode: str, repeat: int) -> dict:
    return {
        "runtime": runtime,
        "backend": backend,
        "case": case["case"],
        "case_kind": case["kind"],
        "mode": mode,
        "draft_block_size": None,
        "prompt_len": case["prompt_len"],
        "max_new": case["max_new"],
        "max_seq": case["max_seq"],
        "repeat": repeat,
        "status": "error",
        "error": None,
        "load_s": None,
        "weights_load_s": None,
        "mtp_load_s": None,
        "processor_build_s": None,
        "warmup_s": None,
        "eos_stopping_disabled": None,
        "ttft_ms": None,
        "prefill_tok_s": None,
        "decode_tokens": None,
        "decode_gpu_tok_s": None,
        "decode_wall_tok_s": None,
        "decode_tok_s": None,
        "decode_ms_per_tok_wall": None,
        "max_rss_bytes": None,
        "mx_peak_memory_bytes": None,
        "mx_active_memory_bytes": None,
        "token_count": None,
        "tokens": [],
        "mlx_version": None,
        "scipy_shim_used": None,
        "finish_reason": None,
        "note": None,
    }


def run_ours_case(ours_bin: pathlib.Path, model: pathlib.Path, mtp: pathlib.Path,
                  case: dict, mode: str, repeat: int, timeout: float) -> dict:
    row = base_row("ours", "bonsai2_llm (research/integration build)", case, mode, repeat)
    cmd = ours_command(ours_bin, model, mtp, case, mode)
    row["note"] = display_cmd(cmd)
    if not ours_bin.exists():
        row["status"] = "unavailable"
        row["error"] = f"missing ours binary: {ours_bin}"
        return row
    if not model.exists():
        row["status"] = "unavailable"
        row["error"] = f"missing ours model: {model}"
        return row
    if mode == "mtp" and not mtp.exists():
        row["status"] = "unavailable"
        row["error"] = f"missing ours MTP head: {mtp}"
        return row

    full = time_wrapped(cmd)
    try:
        r = run_capture(full, env=os.environ.copy(), cwd=str(REPO_ROOT), timeout=timeout)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row

    stderr, stdout = r["stderr"], r["stdout"]
    row["max_rss_bytes"] = parse_maxrss(stderr)

    load_m = LOAD_RE.findall(stderr)
    if load_m:
        try:
            row["load_s"] = float(load_m[-1])
        except Exception:
            pass
    mtp_lines = MTP_LINE_RE.findall(stderr)
    if mtp_lines:
        row["mtp_line"] = mtp_lines[-1].strip()

    if r["timed_out"]:
        row["error"] = f"timeout after {timeout:.0f}s"
        row["status"] = "error"
        return row
    if r["rc"] != 0:
        row["error"] = f"rc={r['rc']}: {tail(stderr, 400)}"
        row["status"] = "error"
        return row

    matches = TIMING_RE.findall(stderr)
    if not matches:
        row["error"] = "timing line not found: " + tail(stderr, 400)
        row["status"] = "error"
        return row

    prompt_tok, ttft_ms, decode_tok, gpu_ms_tok, gpu_tok_s, wall_ms_tok, wall_tok_s = matches[-1]
    row.update({
        "status": "ok",
        "ttft_ms": float(ttft_ms),
        "prefill_tok_s": (float(prompt_tok) * 1000.0 / float(ttft_ms)) if float(ttft_ms) > 0 else None,
        "decode_tokens": int(float(decode_tok)),
        "decode_gpu_tok_s": float(gpu_tok_s),
        "decode_wall_tok_s": float(wall_tok_s),
        "decode_tok_s": float(wall_tok_s),
        "decode_ms_per_tok_wall": float(wall_ms_tok),
        "prompt_tokens_reported": int(prompt_tok),
    })

    tok_match = TOKEN_LINE_RE.findall(stdout)
    if tok_match:
        try:
            toks = [int(x) for x in tok_match[-1].split(",")]
            row["tokens"] = toks
            row["token_count"] = len(toks)
        except Exception:
            pass
    row["elapsed_s"] = r["elapsed_s"]
    return row


def run_mlx_case(script_path: pathlib.Path, python: str, overlay_dir: str | None,
                 pack: pathlib.Path, case: dict, mode: str, block_size: int | None,
                 repeat: int, timeout: float) -> dict:
    row = base_row("mlx", "mlx-vlm + PrismML bundled runtime", case, mode, repeat)
    row["draft_block_size"] = block_size if mode == "mtp" else None
    wcmd = [
        python, str(script_path), "--mlx-worker",
        "--pack", str(pack),
        "--runtime-dir", str(pack / "runtime"),
        "--case-id", case["case"],
        "--prompt-len", str(case["prompt_len"]),
        "--max-new", str(case["max_new"]),
        "--mode", mode,
    ]
    if mode == "mtp" and block_size is not None:
        wcmd += ["--draft-block-size", str(block_size)]
    wcmd += [SHIM_FLAG]
    full = time_wrapped(wcmd)
    env = worker_env(overlay_dir)
    try:
        r = run_capture(full, env=env, cwd=str(REPO_ROOT), timeout=timeout)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row

    row["max_rss_bytes"] = parse_maxrss(r["stderr"])
    data = parse_marked_json(r["stdout"], MLX_RESULT_MARK)
    if data is None:
        row["status"] = "error"
        row["error"] = f"worker rc={r['rc']}; no MLX_RESULT marker; stderr: {tail(r['stderr'], 400)}"
        return row

    row.update({
        "status": data.get("status", "error"),
        "error": data.get("error"),
        "load_s": jnum(data.get("load_s")),
        "weights_load_s": jnum(data.get("weights_load_s")),
        "mtp_load_s": jnum(data.get("mtp_load_s")),
        "processor_build_s": jnum(data.get("processor_build_s")),
        "warmup_s": jnum(data.get("warmup_s")),
        "eos_stopping_disabled": data.get("eos_stopping_disabled"),
        "ttft_ms": jnum(data.get("ttft_ms")),
        "prefill_tok_s": jnum(data.get("prefill_tok_s")),
        "decode_tokens": data.get("decode_tokens"),
        "decode_wall_tok_s": jnum(data.get("decode_wall_tok_s")),
        "decode_tok_s": jnum(data.get("decode_tok_s")),
        "decode_ms_per_tok_wall": (1000.0 / data["decode_wall_tok_s"])
        if isinstance(data.get("decode_wall_tok_s"), (int, float)) and data["decode_wall_tok_s"] > 0 else None,
        "mx_peak_memory_bytes": data.get("mlx_peak_memory_bytes"),
        "mx_active_memory_bytes": data.get("mx_active_memory_bytes"),
        "tokens": data.get("tokens") or [],
        "token_count": data.get("token_count"),
        "mlx_version": data.get("mlx_version"),
        "scipy_shim_used": data.get("scipy_shim_used"),
        "finish_reason": data.get("finish_reason"),
        "note": display_cmd(wcmd),
    })
    row["draft_stats"] = data.get("draft_stats")
    row["mlx_meta"] = {
        "python": data.get("python"),
        "mlx_lm_version": data.get("mlx_lm_version"),
        "mlx_vlm_version": data.get("mlx_vlm_version"),
        "numpy_version": data.get("numpy_version"),
        "transformers_version": data.get("transformers_version"),
        "processor_fallback": data.get("processor_fallback"),
        "processor_error": data.get("processor_error"),
        "prefill_step_size": data.get("prefill_step_size"),
        "warmup_s": jnum(data.get("warmup_s")),
        "warmup_prompt_len": data.get("warmup_prompt_len"),
        "warmup_max_new": data.get("warmup_max_new"),
        "warmup_tokens": data.get("warmup_tokens"),
        "warmup_finish_reason": data.get("warmup_finish_reason"),
        "warmup_error": data.get("warmup_error"),
        "eos_stopping_disabled": data.get("eos_stopping_disabled"),
        "original_eos_ids": data.get("original_eos_ids"),
        "scipy_shim_reason": data.get("scipy_shim_reason"),
        "mlx_peak_memory_after_load_bytes": data.get("mlx_peak_memory_after_load_bytes"),
        "total_gen_wall_s": jnum(data.get("total_gen_wall_s")),
        "prompt_tps_reported": jnum(data.get("prompt_tps_reported")),
        "generation_tps_reported": jnum(data.get("generation_tps_reported")),
        "error_root": data.get("error_root"),
        "traceback_tail": data.get("traceback_tail"),
    }
    row["elapsed_s"] = r["elapsed_s"]
    if row["status"] != "ok" and not row["error"]:
        row["error"] = "worker reported non-ok status"
    return row


def make_unavailable_mlx_row(case: dict, mode: str, block_size: int | None,
                             repeat: int, reason: str) -> dict:
    row = base_row("mlx", "mlx-vlm + PrismML bundled runtime", case, mode, repeat)
    row["draft_block_size"] = block_size if mode == "mtp" else None
    row["status"] = "unavailable"
    row["error"] = reason
    return row


# ---------------------------------------------------------------------------
# Aggregation / summary
# ---------------------------------------------------------------------------

def is_ok(r: dict) -> bool:
    return r.get("status") == "ok"


def filter_rows(rows, runtime=None, case=None, mode=None, block_size="any"):
    out = []
    for r in rows:
        if runtime is not None and r.get("runtime") != runtime:
            continue
        if case is not None and r.get("case") != case:
            continue
        if mode is not None and r.get("mode") != mode:
            continue
        if block_size != "any" and r.get("draft_block_size") != block_size:
            continue
        out.append(r)
    return out


def med_field(rows: list[dict], field: str):
    return median([r.get(field) for r in rows if is_ok(r)])


def first_tokens(rows: list[dict]):
    for r in rows:
        if is_ok(r) and r.get("tokens"):
            return list(r["tokens"])
    return None


def token_match(a, b):
    if not a or not b:
        return None
    n = min(len(a), len(b))
    prefix = 0
    for i in range(n):
        if a[i] == b[i]:
            prefix += 1
        else:
            break
    return {
        "exact": len(a) == len(b) and a == b,
        "prefix_match": prefix,
        "min_len": n,
        "len_a": len(a),
        "len_b": len(b),
        "first_mismatch": next((i for i in range(n) if a[i] != b[i]), None),
    }


def build_summary(rows: list[dict], meta: dict) -> dict:
    summary: dict = {"prefill": [], "decode": [], "load_memory": {}, "parity": [], "status": {}}
    cases = meta.get("cases") or CASES
    prefill_cases = [c for c in cases if c.get("kind") == "prefill"]
    decode_cases = [c for c in cases if c.get("kind") == "decode"]

    def _case_status(all_rows: list[dict], ok_rows: list[dict]) -> str:
        if ok_rows:
            return "ok"
        if all_rows:
            return all_rows[0].get("status") or "error"
        return "no_rows"

    # Prefill comparisons
    for cdef in prefill_cases:
        case = cdef["case"]
        o_all = filter_rows(rows, "ours", case, "base")
        m_all = filter_rows(rows, "mlx", case, "base")
        o = [r for r in o_all if is_ok(r)]
        m = [r for r in m_all if is_ok(r)]
        o_tok = med_field(o, "prefill_tok_s")
        m_tok = med_field(m, "prefill_tok_s")
        o_ttft = med_field(o, "ttft_ms")
        m_ttft = med_field(m, "ttft_ms")
        summary["prefill"].append({
            "case": case,
            "prompt_len": int(cdef.get("prompt_len", 0)),
            "max_new": cdef.get("max_new"),
            "max_seq": cdef.get("max_seq"),
            "ours_prefill_tok_s": jnum(o_tok),
            "mlx_prefill_tok_s": jnum(m_tok),
            "ratio": jnum(safe_div(o_tok, m_tok)),
            "ours_ttft_ms": jnum(o_ttft),
            "mlx_ttft_ms": jnum(m_ttft),
            "ours_decode_wall_tok_s": jnum(med_field(o, "decode_wall_tok_s")),
            "mlx_decode_wall_tok_s": jnum(med_field(m, "decode_wall_tok_s")),
            "ours_status": _case_status(o_all, o),
            "mlx_status": _case_status(m_all, m),
        })

    # Decode comparisons
    for cdef in decode_cases:
        case = cdef["case"]
        # base
        o_b = [r for r in filter_rows(rows, "ours", case, "base") if is_ok(r)]
        m_b = [r for r in filter_rows(rows, "mlx", case, "base") if is_ok(r)]
        o_bg = med_field(o_b, "decode_gpu_tok_s")
        o_bw = med_field(o_b, "decode_wall_tok_s")
        m_bw = med_field(m_b, "decode_wall_tok_s")
        summary["decode"].append({
            "case": case,
            "group": "base",
            "prompt_len": int(cdef.get("prompt_len", 0)),
            "ours_gpu_tok_s": jnum(o_bg),
            "ours_wall_tok_s": jnum(o_bw),
            "mlx_tok_s": jnum(m_bw),
            "mlx_block_size": None,
            "ratio_gpu": jnum(safe_div(o_bg, m_bw)),
            "ratio_wall": jnum(safe_div(o_bw, m_bw)),
            "mlx_all_blocks": [],
        })
        # mtp
        o_m = [r for r in filter_rows(rows, "ours", case, "mtp") if is_ok(r)]
        o_mg = med_field(o_m, "decode_gpu_tok_s")
        o_mw = med_field(o_m, "decode_wall_tok_s")
        mlx_mtp = [r for r in filter_rows(rows, "mlx", case, "mtp") if is_ok(r)]
        bs_values = sorted({r.get("draft_block_size") for r in mlx_mtp},
                           key=lambda x: (x is None, x))
        block_rows = []
        for bs in bs_values:
            brs = [r for r in mlx_mtp if r.get("draft_block_size") == bs]
            bt = med_field(brs, "decode_wall_tok_s")
            block_rows.append({"block_size": bs, "tok_s": jnum(bt)})
        best = max(block_rows, key=lambda x: x["tok_s"] if x["tok_s"] is not None else -1) if block_rows else None
        m_mw = best["tok_s"] if best else None
        m_bs = best["block_size"] if best else None
        summary["decode"].append({
            "case": case,
            "group": "mtp",
            "ours_gpu_tok_s": jnum(o_mg),
            "ours_wall_tok_s": jnum(o_mw),
            "mlx_tok_s": jnum(m_mw),
            "mlx_block_size": m_bs,
            "ratio_gpu": jnum(safe_div(o_mg, m_mw)),
            "ratio_wall": jnum(safe_div(o_mw, m_mw)),
            "mlx_all_blocks": block_rows,
            "ours_mtp_line": next((r.get("mtp_line") for r in o_m if r.get("mtp_line")), None),
            "mlx_draft_stats": next((r.get("draft_stats") for r in mlx_mtp
                                     if r.get("draft_block_size") == m_bs and r.get("draft_stats")), None),
        })

    # Load / memory
    o_base = [r for r in filter_rows(rows, "ours", mode="base") if is_ok(r)]
    o_mtp = [r for r in filter_rows(rows, "ours", mode="mtp") if is_ok(r)]
    m_base = [r for r in filter_rows(rows, "mlx", mode="base") if is_ok(r)]
    m_mtp = [r for r in filter_rows(rows, "mlx", mode="mtp") if is_ok(r)]
    all_o = [r for r in filter_rows(rows, "ours") if is_ok(r)]
    all_m = [r for r in filter_rows(rows, "mlx") if is_ok(r)]
    summary["load_memory"] = {
        "ours_load_base_s": jnum(med_field(o_base, "load_s")),
        "ours_load_mtp_s": jnum(med_field(o_mtp, "load_s")),
        "mlx_load_base_s": jnum(med_field(m_base, "load_s")),
        "mlx_load_mtp_s": jnum(med_field(m_mtp, "load_s")),
        "ours_max_rss_bytes": max([r["max_rss_bytes"] for r in all_o if isinstance(r.get("max_rss_bytes"), int)], default=None),
        "mlx_max_rss_bytes": max([r["max_rss_bytes"] for r in all_m if isinstance(r.get("max_rss_bytes"), int)], default=None),
        "mlx_peak_memory_bytes": max([r["mx_peak_memory_bytes"] for r in all_m if isinstance(r.get("mx_peak_memory_bytes"), int)], default=None),
        "mlx_active_memory_bytes": max([r["mx_active_memory_bytes"] for r in all_m if isinstance(r.get("mx_active_memory_bytes"), int)], default=None),
        "ours_weights_load_s": jnum(med_field(o_base, "load_s")),
        "mlx_weights_load_s": jnum(med_field(m_base, "weights_load_s")),
        "mlx_processor_build_s": jnum(med_field(m_base, "processor_build_s")),
    }

    # Parity
    for cdef in cases:
        case = cdef["case"]
        modes = cdef.get("modes") or ["base"]
        for mode in modes:
            if case.startswith("pp") and mode == "mtp":
                continue
            o_rows = [r for r in filter_rows(rows, "ours", case, mode) if is_ok(r)]
            m_rows = [r for r in filter_rows(rows, "mlx", case, mode) if is_ok(r)]
            o_toks = first_tokens(o_rows)
            m_toks = first_tokens(m_rows)
            entry = {
                "case": case, "mode": mode,
                "ours_tokens": len(o_toks) if o_toks else None,
                "mlx_tokens": len(m_toks) if m_toks else None,
                "match": token_match(o_toks, m_toks),
            }
            if mode == "mtp" and m_rows:
                # best block size representative tokens
                by_bs = {}
                for r in m_rows:
                    bs = r.get("draft_block_size")
                    by_bs.setdefault(bs, r)
                entry["mlx_blocks"] = {
                    str(bs): token_match(o_toks, (r.get("tokens") or None))
                    for bs, r in sorted(by_bs.items(), key=lambda kv: (kv[0] is None, kv[0]))
                }
            if o_toks and case.startswith("pos") and mode == "base":
                o_mtp_toks = first_tokens([r for r in filter_rows(rows, "ours", case, "mtp") if is_ok(r)])
                if o_mtp_toks:
                    entry["ours_base_vs_mtp"] = token_match(o_toks, o_mtp_toks)
            summary["parity"].append(entry)

    # Availability status
    for runtime in ("ours", "mlx"):
        rs = filter_rows(rows, runtime)
        summary["status"][runtime] = {
            "total": len(rs),
            "ok": sum(1 for r in rs if r.get("status") == "ok"),
            "error": sum(1 for r in rs if r.get("status") == "error"),
            "unavailable": sum(1 for r in rs if r.get("status") == "unavailable"),
        }
    return summary


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "runtime", "backend", "case", "case_kind", "mode", "draft_block_size",
    "prompt_len", "max_new", "max_seq", "repeat", "status", "error",
    "load_s", "weights_load_s", "mtp_load_s", "processor_build_s",
    "warmup_s", "eos_stopping_disabled",
    "ttft_ms", "prefill_tok_s", "decode_tokens", "decode_gpu_tok_s",
    "decode_wall_tok_s", "decode_tok_s", "decode_ms_per_tok_wall",
    "max_rss_bytes", "mx_peak_memory_bytes", "mx_active_memory_bytes",
    "token_count", "tokens", "mlx_version", "scipy_shim_used", "finish_reason", "note",
]


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in CSV_FIELDS:
                v = r.get(k)
                if k == "tokens" and isinstance(v, (list, tuple)):
                    v = " ".join(str(x) for x in v)
                elif isinstance(v, (dict, list, tuple)):
                    v = json.dumps(v, default=str)
                out[k] = v
            w.writerow(out)


def fmt(v, nd=2, default="—"):
    if v is None:
        return default
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return default
        return f"{v:.{nd}f}"
    return str(v)


def gb(b):
    if isinstance(b, (int, float)) and b > 0:
        return b / 1e9
    return None


def stage_label(tag: str) -> str:
    m = re.match(r"^stage(\d+)$", str(tag or ""))
    if m:
        return f"Stage {m.group(1)}"
    return str(tag or "Stage")


def _axes_text(cases: list[dict], kind: str) -> tuple[str, str]:
    subset = [c for c in cases if c.get("kind") == kind]
    if not subset:
        return "", ""
    names = " / ".join(c["case"] for c in subset)
    max_news = sorted({c.get("max_new") for c in subset if c.get("max_new") is not None})
    max_seqs = sorted({c.get("max_seq") for c in subset if c.get("max_seq") is not None})
    mn = "/".join(str(x) for x in max_news)
    ms = "/".join(str(x) for x in max_seqs)
    return names, f"max-new {mn}, max-seq {ms}"


def write_summary_md(path: pathlib.Path, meta: dict, summary: dict, rows: list[dict]) -> None:
    tag = meta.get("tag") or "stage9"
    label = stage_label(tag)
    cases = meta.get("cases") or CASES
    L = []
    L.append(f"# {label} MLX Long-Context Comparison — Ternary-Bonsai-2.5-27B")
    L.append("")
    L.append(f"- Tag: `{tag}` (task `{meta.get('task')}`)")
    L.append("")
    L.append(f"- Generated: `{meta.get('generated_at')}`")
    L.append(f"- Host: `{meta.get('host', {}).get('machine')}` / macOS `{meta.get('host', {}).get('mac_ver', '')}`")
    L.append(f"- Repo: `{meta.get('repo_root')}` @ `{meta.get('git_head')}`")
    L.append(f"- Ours: `{meta.get('ours_bin')}` (exists={meta.get('ours_bin_exists')})")
    L.append(f"- Model: `{meta.get('model')}` (+ MTP `{meta.get('mtp_model')}`)")
    L.append(f"- MLX pack: `{meta.get('mlx_pack')}`")
    mlx_env = meta.get("mlx", {})
    sel = mlx_env.get("selected") or {}
    L.append(f"- MLX selected python: `{sel.get('python')}` (mlx `{sel.get('mlx_version')}`, mlx_lm `{sel.get('mlx_lm_version')}`, mlx_vlm `{sel.get('mlx_vlm_version')}`, python `{sel.get('python_version')}`)")
    L.append(f"- MLX capabilities: `{json.dumps(sel.get('capabilities', {}))}`; scipy/sklearn import shim used: `{sel.get('scipy_shim_used')}`")
    L.append(f"- MLX overlay mlx_lm: `{mlx_env.get('overlay_mlx_lm')}`")
    L.append("- MLX benchmark overrides: untimed warmup per worker (min(128,P)-token prompt, max_new>=4, same stream_generate path); EOS stopping disabled with a never-stop callable so both engines emit exactly max_new greedy tokens (HF eos includes 248046, the prompt's first generated token; ours header eos=248044).")
    L.append(f"- Prompt ids: `{meta.get('prompt_formula')}` (identical ids to both engines); greedy temp=0")
    L.append(f"- Cases: {', '.join(c['case'] for c in cases)}"
             + (" (8K cases skipped via --skip-8192)" if meta.get("skip_8192") else ""))
    L.append("")
    if meta.get("stage_changes"):
        L.append(f"## {label} changes")
        L.append("")
        for ch in meta.get("stage_changes", []):
            L.append(f"- {ch}")
        L.append("")
    p_names, p_axes = _axes_text(cases, "prefill")
    L.append(f"## Prefill ({p_names}, {p_axes})")
    L.append("")
    L.append("| Case | P | Ours prefill tok/s | Ours TTFT (ms) | MLX prefill tok/s | MLX TTFT (ms) | Ours/MLX | Ours decode wall | MLX decode wall |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in summary.get("prefill", []):
        ratio_s = f"{p['ratio']:.3f}×" if isinstance(p.get("ratio"), (int, float)) else "—"
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            p["case"], p["prompt_len"],
            fmt(p["ours_prefill_tok_s"], 2), fmt(p["ours_ttft_ms"], 1),
            fmt(p["mlx_prefill_tok_s"], 2), fmt(p["mlx_ttft_ms"], 1),
            ratio_s,
            fmt(p["ours_decode_wall_tok_s"], 2), fmt(p["mlx_decode_wall_tok_s"], 2)))
    L.append("")
    d_names, d_axes = _axes_text(cases, "decode")
    L.append(f"## Long-context decode ({d_axes})")
    L.append("")
    L.append("| Case | Mode | Ours GPU tok/s | Ours wall tok/s | MLX tok/s | MLX block | GPU/MLX | Wall/MLX |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for d in summary.get("decode", []):
        label = "Base" if d["group"] == "base" else "Adaptive MTP"
        rg = f"{d['ratio_gpu']:.3f}×" if isinstance(d.get("ratio_gpu"), (int, float)) else "—"
        rw = f"{d['ratio_wall']:.3f}×" if isinstance(d.get("ratio_wall"), (int, float)) else "—"
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            d["case"], label,
            fmt(d["ours_gpu_tok_s"], 2), fmt(d["ours_wall_tok_s"], 2),
            fmt(d["mlx_tok_s"], 2), fmt(d["mlx_block_size"], 0, "—"),
            rg, rw))
        if d.get("mlx_all_blocks"):
            blocks = ", ".join(f"bs{int(b['block_size'])}={fmt(b['tok_s'], 2)}" for b in d["mlx_all_blocks"])
            L.append(f"| | | | | | _MLX blocks: {blocks}_ | | |")
        if d.get("ours_mtp_line"):
            safe_line = str(d["ours_mtp_line"]).replace("|", "\\|")
            L.append(f"| | | | | | _{safe_line}_ | | |")
    L.append("")
    L.append("## Load time & memory footprint")
    L.append("")
    lm = summary.get("load_memory", {})
    L.append("| Metric | Ours | MLX |")
    L.append("| --- | ---: | ---: |")
    L.append(f"| Weights load base (s) | {fmt(lm.get('ours_load_base_s'), 3)} | {fmt(lm.get('mlx_load_base_s'), 3)} |")
    L.append(f"| Weights load + MTP (s) | {fmt(lm.get('ours_load_mtp_s'), 3)} | {fmt(lm.get('mlx_load_mtp_s'), 3)} |")
    L.append(f"| Max RSS (GB, /usr/bin/time -l) | {fmt(gb(lm.get('ours_max_rss_bytes')), 3)} | {fmt(gb(lm.get('mlx_max_rss_bytes')), 3)} |")
    L.append(f"| MLX allocator peak (GB) | — | {fmt(gb(lm.get('mlx_peak_memory_bytes')), 3)} |")
    L.append(f"| MLX active memory (GB) | — | {fmt(gb(lm.get('mlx_active_memory_bytes')), 3)} |")
    L.append(f"| MLX processor build (s) | — | {fmt(lm.get('mlx_processor_build_s'), 3)} |")
    L.append("")
    L.append("## Greedy token parity (ours vs MLX)")
    L.append("")
    L.append("| Case | Mode | Ours tokens | MLX tokens | Exact match | Matching prefix |")
    L.append("| --- | --- | ---: | ---: | --- | --- |")
    for p in summary.get("parity", []):
        m = p.get("match")
        exact = m["exact"] if m else None
        prefix = f"{m['prefix_match']}/{m['min_len']}" if m else "—"
        L.append(f"| {p['case']} | {p['mode']} | {fmt(p['ours_tokens'])} | {fmt(p['mlx_tokens'])} | {fmt(exact)} | {prefix} |")
        if p.get("ours_base_vs_mtp"):
            om = p["ours_base_vs_mtp"]
            L.append(f"| {p['case']} | ours base vs ours MTP | | | {fmt(om['exact'])} | {om['prefix_match']}/{om['min_len']} |")
    L.append("")
    L.append("## Status")
    L.append("")
    L.append(f"- Ours rows: `{json.dumps(summary.get('status', {}).get('ours', {}))}`")
    L.append(f"- MLX rows: `{json.dumps(summary.get('status', {}).get('mlx', {}))}`")
    errors = [r for r in rows if r.get("status") != "ok"]
    if errors:
        L.append("")
        L.append("### Non-ok rows / diagnostics")
        L.append("")
        for r in errors:
            L.append(f"- `{r.get('runtime')}` `{r.get('case')}` `{r.get('mode')}` bs={r.get('draft_block_size')} → **{r.get('status')}**: {tail(str(r.get('error')), 300)}")
    L.append("")
    L.append("## Methodology / limitations")
    L.append("")
    for n in meta.get("notes", NOTES):
        L.append(f"- {n}")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
# Chart (PIL)
# ---------------------------------------------------------------------------

def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    paths = []
    if bold:
        paths += ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                  "/System/Library/Fonts/Supplemental/Arial.ttf",
                  "/System/Library/Fonts/Helvetica.ttc"]
    else:
        paths += ["/System/Library/Fonts/Supplemental/Arial.ttf",
                  "/System/Library/Fonts/Helvetica.ttc",
                  "/System/Library/Fonts/SFNS.ttf"]
    for p in paths:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _wrap_text(draw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        try:
            width = draw.textlength(trial, font=font)
        except Exception:
            width = len(trial) * 7
        if width <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def render_chart(summary: dict, rows: list[dict], out_path: pathlib.Path, meta: dict | None = None) -> bool:
    try:
        from PIL import Image, ImageDraw
    except Exception as e:
        print(f"CHART_SKIP: PIL unavailable in {sys.executable}: {type(e).__name__}: {e}")
        return False

    meta = meta or {}
    W, H = 1600, 1020
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)

    c_text = "#0F172A"
    c_sub = "#475569"
    c_grid = "#CBD5E1"
    c_bg = "#F8FAFC"
    c_border = "#CBD5E1"
    c_ours_gpu = "#0F766E"
    c_ours_wall = "#38BDF8"
    c_mlx_base = "#64748B"
    c_mlx_mtp = "#F59E0B"
    c_good = "#065F46"
    c_bad = "#B91C1C"

    f_title = _font(28, True)
    f_sub = _font(14, False)
    f_panel = _font(17, True)
    f_axis = _font(12, False)
    f_label = _font(12, True)
    f_val = _font(11, True)
    f_small = _font(10, False)
    f_tbl = _font(13, False)
    f_tbl_b = _font(13, True)
    f_tiny = _font(9, False)

    tag = meta.get("tag") or "stage9"
    label = stage_label(tag)
    cases = meta.get("cases") or CASES
    p_names, p_axes = _axes_text(cases, "prefill")
    d_names, d_axes = _axes_text(cases, "decode")

    # Header
    d.text((40, 24), f"Ternary-Bonsai-2.5-27B on Apple M5 Pro — Ours vs Official Apple MLX ({label} long-context)",
           font=f_title, fill=c_text)
    subtitle = (f"Same deterministic synthetic prompt ids (bench_daemon formula) • greedy temp=0 • "
                f"{p_names} ({p_axes}) • {d_names} decode ({d_axes})")
    d.text((40, 62), subtitle, font=f_sub, fill=c_sub)
    sel = (meta.get("mlx") or {}).get("selected") or {}
    env_line = (f"Ours: bonsai2_llm (research/integration)   |   MLX: mlx-vlm {sel.get('mlx_vlm_version') or '?'} + PrismML bundled runtime "
                f"(mlx {sel.get('mlx_version') or '?'}, python {sel.get('python_version') or '?'})")
    d.text((40, 83), env_line, font=f_small, fill=c_sub)
    d.line([(40, 104), (W - 40, 104)], fill=c_border, width=1)

    def panel(x, y, w, h, title):
        d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=c_bg, outline=c_border, width=1)
        d.text((x + 16, y + 12), title, font=f_panel, fill=c_text)

    def legend_item(x, y, color, label, font=f_axis):
        d.rounded_rectangle([x, y + 1, x + 14, y + 13], radius=3, fill=color)
        d.text((x + 20, y), label, font=font, fill=c_sub)
        return x + 20 + int(d.textlength(label, font=font)) + 22

    # ---------------- Panel A: prefill ----------------
    px, py, pw, ph = 40, 118, 745, 372
    panel(px, py, pw, ph, "A. Prefill (TTFT) throughput — tokens/sec")

    left, right = px + 78, px + pw - 26
    top, bottom = py + 78, py + ph - 58
    prefill = summary.get("prefill", [])
    vals = []
    for p in prefill:
        for k in ("ours_prefill_tok_s", "mlx_prefill_tok_s"):
            if isinstance(p.get(k), (int, float)):
                vals.append(float(p[k]))
    vmax = max(vals, default=1.0) * 1.22 if vals else 1.0
    if vmax <= 0:
        vmax = 1.0
    for i in range(5):
        yv = bottom - (bottom - top) * i / 4.0
        d.line([(left, yv), (right, yv)], fill=c_grid, width=1)
        d.text((left - 8, yv), f"{vmax * i / 4.0:.0f}", font=f_axis, fill=c_sub, anchor="rm")
    d.text((px + 14, (top + bottom) / 2), "tok/s", font=f_axis, fill=c_sub, anchor="lm")

    n_groups = max(1, len(prefill))
    group_w = (right - left) / n_groups
    bar_w = 44
    gap = 12
    for i, p in enumerate(prefill):
        cx = left + group_w * (i + 0.5)
        x1 = cx - (bar_w * 2 + gap) / 2
        x2 = x1 + bar_w + gap
        for j, (key, col, lab) in enumerate(((("ours_prefill_tok_s"), c_ours_gpu, "Ours"),
                                             (("mlx_prefill_tok_s"), c_mlx_base, "MLX"))):
            v = p.get(key)
            x = x1 if j == 0 else x2
            if isinstance(v, (int, float)) and v > 0:
                h = (bottom - top) * (float(v) / vmax)
                d.rounded_rectangle([x, bottom - h, x + bar_w, bottom], radius=4, fill=col)
                d.text((x + bar_w / 2, bottom - h - 4), f"{float(v):.1f}", font=f_val, fill=c_text, anchor="mb")
            else:
                d.text((x + bar_w / 2, bottom - 8), "N/A", font=f_small, fill=c_sub, anchor="mb")
        d.text((cx, bottom + 12), p["case"], font=f_label, fill=c_text, anchor="ma")
        d.text((cx, bottom + 28), f"P={p.get('prompt_len')}", font=f_small, fill=c_sub, anchor="ma")
        r = p.get("ratio")
        if isinstance(r, (int, float)):
            txt = f"{r:.2f}×"
            d.text((cx, top - 4), txt, font=f_label, fill=c_good, anchor="mb")

    lx2 = left
    lx2 = legend_item(lx2, py + 46, c_ours_gpu, "Ours prefill tok/s")
    lx2 = legend_item(lx2, py + 46, c_mlx_base, "MLX prefill tok/s")

    # ---------------- Panel B: decode ----------------
    qx, qy, qw, qh = 815, 118, 745, 372
    panel(qx, qy, qw, qh, "B. Long-context decode throughput — tokens/sec")
    lx = qx + 16
    ly = qy + 46
    lx = legend_item(lx, ly, c_ours_gpu, "Ours GPU")
    lx = legend_item(lx, ly, c_ours_wall, "Ours wall")
    lx = legend_item(lx, ly, c_mlx_base, "MLX Base")
    lx = legend_item(lx, ly, c_mlx_mtp, "MLX MTP (best K)")

    left, right = qx + 78, qx + qw - 24
    top, bottom = qy + 82, qy + qh - 62
    dec = summary.get("decode", [])
    vals = []
    for e in dec:
        for k in ("ours_gpu_tok_s", "ours_wall_tok_s", "mlx_tok_s"):
            if isinstance(e.get(k), (int, float)):
                vals.append(float(e[k]))
    vmax = max(vals, default=1.0) * 1.22 if vals else 1.0
    if vmax <= 0:
        vmax = 1.0
    for i in range(5):
        yv = bottom - (bottom - top) * i / 4.0
        d.line([(left, yv), (right, yv)], fill=c_grid, width=1)
        d.text((left - 8, yv), f"{vmax * i / 4.0:.0f}", font=f_axis, fill=c_sub, anchor="rm")
    d.text((qx + 14, (top + bottom) / 2), "tok/s", font=f_axis, fill=c_sub, anchor="lm")

    n_groups = max(1, len(dec))
    group_w = (right - left) / n_groups
    bar_w = 40
    gap = 8
    for i, e in enumerate(dec):
        cx = left + group_w * (i + 0.5)
        x1 = cx - (bar_w * 3 + gap * 2) / 2
        is_mtp = e.get("group") == "mtp"
        mlx_col = c_mlx_mtp if is_mtp else c_mlx_base
        series = [
            (e.get("ours_gpu_tok_s"), c_ours_gpu),
            (e.get("ours_wall_tok_s"), c_ours_wall),
            (e.get("mlx_tok_s"), mlx_col),
        ]
        for j, (v, col) in enumerate(series):
            x = x1 + j * (bar_w + gap)
            if isinstance(v, (int, float)) and v > 0:
                h = (bottom - top) * (float(v) / vmax)
                d.rounded_rectangle([x, bottom - h, x + bar_w, bottom], radius=4, fill=col)
                d.text((x + bar_w / 2, bottom - h - 4), f"{float(v):.1f}", font=f_val, fill=c_text, anchor="mb")
            else:
                d.text((x + bar_w / 2, bottom - 8), "N/A", font=f_tiny, fill=c_sub, anchor="mb")
        d.text((cx, bottom + 10), e["case"], font=f_label, fill=c_text, anchor="ma")
        if not is_mtp:
            sub = "Base"
        elif e.get("mlx_block_size") is not None:
            sub = f"Adaptive MTP · MLX bs{int(e['mlx_block_size'])}"
        else:
            sub = "Adaptive MTP"
        d.text((cx, bottom + 26), sub, font=f_small, fill=c_sub, anchor="ma")
        r = e.get("ratio_wall")
        if isinstance(r, (int, float)):
            d.text((cx, top - 4), f"wall {r:.2f}×", font=f_label, fill=c_good, anchor="mb")

    # ---------------- Panel C: load & memory table ----------------
    tx, ty, tw, th = 40, 510, 745, 440
    panel(tx, ty, tw, th, "C. Load time & memory footprint")
    lm = summary.get("load_memory", {})
    o_rss = gb(lm.get("ours_max_rss_bytes"))
    m_rss = gb(lm.get("mlx_max_rss_bytes"))
    m_peak = gb(lm.get("mlx_peak_memory_bytes"))
    m_active = gb(lm.get("mlx_active_memory_bytes"))
    table_rows = [
        ("Weights load base (s)", fmt(lm.get("ours_load_base_s"), 3), fmt(lm.get("mlx_load_base_s"), 3)),
        ("Weights load + MTP (s)", fmt(lm.get("ours_load_mtp_s"), 3), fmt(lm.get("mlx_load_mtp_s"), 3)),
        ("Max RSS (GB, time -l)", fmt(o_rss, 3), fmt(m_rss, 3)),
        ("MLX allocator peak (GB)", "—", fmt(m_peak, 3)),
        ("MLX active memory (GB)", "—", fmt(m_active, 3)),
        ("MLX processor build (s)", "—", fmt(lm.get("mlx_processor_build_s"), 3)),
    ]
    cx0 = tx + 22
    c1 = cx0 + 300
    c2 = c1 + 185
    ry = ty + 56
    rh = 38
    d.text((c1, ry), "Ours", font=f_tbl_b, fill=c_text, anchor="ma")
    d.text((c2, ry), "MLX", font=f_tbl_b, fill=c_text, anchor="ma")
    d.line([(cx0, ry + 24), (tx + tw - 22, ry + 24)], fill=c_border, width=1)
    ry += 34
    for label, a, b in table_rows:
        d.text((cx0, ry + 8), label, font=f_tbl, fill=c_sub)
        d.text((c1, ry + 8), a, font=f_tbl_b if a != "—" else f_tbl, fill=c_text, anchor="ma")
        d.text((c2, ry + 8), b, font=f_tbl_b if b != "—" else f_tbl, fill=c_text, anchor="ma")
        d.line([(cx0, ry + rh - 4), (tx + tw - 22, ry + rh - 4)], fill="#E2E8F0", width=1)
        ry += rh

    # Status line
    st = summary.get("status", {})
    o_st = st.get("ours", {})
    m_st = st.get("mlx", {})
    d.text((cx0, ry + 10), f"Runs: ours ok {o_st.get('ok', 0)}/{o_st.get('total', 0)}   |   "
                          f"MLX ok {m_st.get('ok', 0)}/{m_st.get('total', 0)} (unavailable {m_st.get('unavailable', 0)}, error {m_st.get('error', 0)})",
           font=f_tbl, fill=c_sub)
    ry += 48
    # Parity quick row
    parity_lines = []
    for p in summary.get("parity", [])[:7]:
        m = p.get("match")
        if m:
            ok = "exact" if m["exact"] else f"prefix {m['prefix_match']}/{m['min_len']}"
            parity_lines.append(f"{p['case']}/{p['mode']}: {ok}")
    if parity_lines:
        d.text((cx0, ry), "Greedy parity vs ours: " + " · ".join(parity_lines[:4]), font=f_small, fill=c_sub)
        if len(parity_lines) > 4:
            d.text((cx0, ry + 18), " · ".join(parity_lines[4:]), font=f_small, fill=c_sub)

    # ---------------- Panel D: parity & notes ----------------
    nx, ny, nw, nh = 815, 510, 745, 440
    panel(nx, ny, nw, nh, "D. Parity, environment & methodology notes")
    lines = []
    # parity summary lines
    for p in summary.get("parity", []):
        m = p.get("match")
        if m is None:
            lines.append(f"• {p['case']}/{p['mode']}: no comparable tokens (ours={p.get('ours_tokens')}, mlx={p.get('mlx_tokens')})")
        else:
            verdict = "EXACT MATCH" if m["exact"] else f"prefix {m['prefix_match']}/{m['min_len']} (first diff {m['first_mismatch']})"
            lines.append(f"• {p['case']}/{p['mode']}: ours {p.get('ours_tokens')} vs mlx {p.get('mlx_tokens')} tokens — {verdict}")
    lines.append("• MLX MTP rows: fixed draft_block_size 2 (K=1) / 3 (K=2); ours Adaptive k∈{1,2}; best MLX block plotted.")
    lines.append("• MLX untimed warmup per worker (min(128,P) tokens, max_new>=4, same path) absorbs Metal/JIT compile; ours shader compile is inside model load before TTFT.")
    lines.append("• MLX EOS stopping disabled (never-stop) so both engines emit exactly max_new tokens; HF eos includes 248046 (prompt's first generated token), ours header eos=248044.")
    lines.append("• Ours TTFT = GPU command-buffer time (prefill + lm_head/argmax); MLX TTFT = synced wall incl first token; MLX prefill single-pass (prefill_step_size=None).")
    for ch in (meta.get("stage_changes") or []):
        lines.append("• " + ch)
    lines.append("• Ours MTP drafter prefill is inside TTFT; MLX yields first token before drafter prefill, so MLX MTP decode span includes that one-time cost.")
    lines.append("• Load times: ours 'Loaded ... in X s'; MLX weights load (load_processor=False) + optional MTP head; tokenizer/processor build reported separately.")
    lines.append("• MLX env: system python + pure-python mlx_lm overlay from uv tool env; scipy/sklearn import shim only when scipy fails under numpy2 ABI (no pip installs).")
    lines.append("• Memory: /usr/bin/time -l max RSS for both processes; MLX also mx.get_peak_memory() (allocator peak).")
    sel_note = sel.get("scipy_shim_used")
    lines.append(f"• MLX scipy_shim_used={sel_note}; mlx_vlm={sel.get('mlx_vlm_version')}; mlx={sel.get('mlx_version')}; numpy={sel.get('numpy_version')}.")
    # diagnostics for non-ok
    for r in [r for r in rows if r.get("status") != "ok"]:
        if r.get("runtime") == "mlx":
            lines.append(f"• MLX {r.get('case')}/{r.get('mode')} bs={r.get('draft_block_size')}: {r.get('status')} — {tail(str(r.get('error')), 110)}")

    ycur = ny + 54
    for ln in lines:
        wrapped = _wrap_text(d, ln, f_small, nw - 36)
        for w in wrapped:
            if ycur > ny + nh - 20:
                break
            d.text((nx + 18, ycur), w, font=f_small, fill=c_text)
            ycur += 16
        ycur += 3
        if ycur > ny + nh - 20:
            break

    # Footer
    d.line([(40, 968), (W - 40, 968)], fill=c_border, width=1)
    foot = f"Generated by scripts/bench_mlx_stage9.py  •  {meta.get('generated_at', '')}  •  repo {meta.get('repo_root', '')} @ {meta.get('git_head')}"
    d.text((40, 980), foot, font=f_small, fill=c_sub)
    d.text((W - 40, 980), f"Outputs: .research/mlx_{tag}_results.{{json,csv}} + mlx_{tag}_summary.md",
           font=f_small, fill=c_sub, anchor="ra")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return True


def render_chart_with_fallback(script_path: pathlib.Path, summary: dict, rows: list[dict],
                               meta: dict, out_path: pathlib.Path, results_json_path: pathlib.Path,
                               tag: str = "stage10") -> bool:
    try:
        import PIL  # noqa: F401
        return render_chart(summary, rows, out_path, meta)
    except Exception as e_pil:
        # Fallback: delegate chart rendering to a known Python with Pillow (anaconda), reading saved JSON.
        for py in ["/opt/anaconda3/bin/python3", sys.executable]:
            if not pathlib.Path(py).exists():
                continue
            cmd = [py, str(script_path), "--render-chart-from", str(results_json_path),
                   "--chart-out", str(out_path), "--tag", str(tag)]
            r = run_capture(cmd, env=os.environ.copy(), cwd=str(REPO_ROOT), timeout=120)
            if r["rc"] == 0 and out_path.exists():
                return True
        print(f"CHART_SKIP: PIL render failed ({type(e_pil).__name__}: {e_pil}) and fallback failed")
        return False


# ---------------------------------------------------------------------------
# Dry run & main
# ---------------------------------------------------------------------------

def plan_mlx_jobs(mlx_mtp_block_sizes: list[int], cases: list[dict] | None = None):
    jobs = []
    for case in (cases if cases is not None else CASES):
        for mode in case["modes"]:
            if mode == "base":
                jobs.append((case, "base", None))
            else:
                for bs in mlx_mtp_block_sizes:
                    jobs.append((case, "mtp", bs))
    return jobs


def task_name_for_tag(tag: str) -> str:
    return "T15_mlx_longctx_bench" if tag == "stage9" else "T24_mlx_stage10_resweep"


def print_dry_run(args, ours_bin, model, mtp, pack, overlay_dir, overlay_src,
                  probes, selected, jobs, cases: list[dict] | None = None,
                  tag: str = "stage10", skip_8192: bool = False) -> None:
    cases = cases if cases is not None else CASES
    out = {
        "task": task_name_for_tag(tag),
        "tag": tag,
        "skip_8192": skip_8192,
        "outputs": {
            "json": f".research/mlx_{tag}_results.json",
            "csv": f".research/mlx_{tag}_results.csv",
            "summary_md": f".research/mlx_{tag}_summary.md",
            "comparison_png": f".research/mlx_{tag}_comparison.png",
        },
        "cases": [c["case"] for c in cases],
        "dry_run": True,
        "repo_root": str(REPO_ROOT),
        "ours_bin": str(ours_bin),
        "ours_bin_exists": ours_bin.exists(),
        "model": str(model),
        "model_exists": model.exists(),
        "mtp_model": str(mtp),
        "mtp_model_exists": mtp.exists(),
        "mlx_pack": str(pack) if pack else None,
        "mlx_pack_exists": bool(pack and pack.exists()),
        "mlx_lm_overlay_src": overlay_src,
        "mlx_lm_overlay_dir": overlay_dir,
        "probes": [
            {"python": p.get("python"), "ok": p.get("ok"), "capabilities": p.get("capabilities"),
             "mlx_version": p.get("mlx_version"), "scipy_shim_used": p.get("scipy_shim_used"),
             "errors": p.get("errors")}
            for p in probes
        ],
        "selected_mlx": (
            {"python": selected.get("python"), "capabilities": selected.get("capabilities"),
             "mlx_version": selected.get("mlx_version"), "mlx_lm_version": selected.get("mlx_lm_version"),
             "mlx_vlm_version": selected.get("mlx_vlm_version"), "scipy_shim_used": selected.get("scipy_shim_used")}
            if selected else None
        ),
        "ours_commands": [],
        "mlx_commands": [],
    }
    for case in cases:
        for mode in case["modes"]:
            cmd = ours_command(ours_bin, model, mtp, case, mode)
            out["ours_commands"].append({
                "case": case["case"], "mode": mode,
                "prompt_len": case["prompt_len"], "max_new": case["max_new"], "max_seq": case["max_seq"],
                "command": display_cmd(time_wrapped(cmd), 400),
                "will_run": bool(ours_bin.exists() and model.exists() and (mode != "mtp" or mtp.exists())),
            })
    if pack and selected:
        for case, mode, bs in jobs:
            needs_mtp = mode == "mtp"
            cap = selected.get("capabilities", {})
            can = bool(cap.get("base_vlm")) and (not needs_mtp or cap.get("mtp"))
            wcmd = [selected.get("python"), str(SCRIPT_PATH), "--mlx-worker", "--pack", str(pack),
                    "--runtime-dir", str(pack / "runtime"), "--case-id", case["case"],
                    "--prompt-len", str(case["prompt_len"]), "--max-new", str(case["max_new"]),
                    "--mode", mode]
            if mode == "mtp" and bs is not None:
                wcmd += ["--draft-block-size", str(bs)]
            wcmd += [SHIM_FLAG]
            out["mlx_commands"].append({
                "case": case["case"], "mode": mode, "draft_block_size": bs,
                "prompt_len": case["prompt_len"], "max_new": case["max_new"],
                "command": display_cmd(time_wrapped(wcmd), 420),
                "will_run": can,
                "reason": None if can else f"capability missing: capabilities={cap}",
            })
    print(f"=== {out['task']} DRY RUN (tag={tag}, skip_8192={skip_8192}) ===")
    print(f"cases             : {', '.join(out['cases'])}")
    print(f"outputs           : {out['outputs']}")
    print(f"repo_root         : {out['repo_root']}")
    print(f"ours binary       : {out['ours_bin']} (exists={out['ours_bin_exists']})")
    print(f"model / mtp       : {out['model']} (exists={out['model_exists']}) / {out['mtp_model']} (exists={out['mtp_model_exists']})")
    print(f"mlx pack          : {out['mlx_pack']} (exists={out['mlx_pack_exists']})")
    print(f"mlx_lm overlay    : {overlay_src} -> {overlay_dir}")
    print("MLX probes:")
    for p in out["probes"]:
        print(f"  - {p['python']}: ok={p['ok']} caps={p['capabilities']} "
              f"mlx={p['mlx_version']} shim={p.get('scipy_shim_used')} "
              f"errors={list((p.get('errors') or {}).keys())}")
    if selected:
        print(f"selected MLX      : {out['selected_mlx']['python']} caps={out['selected_mlx']['capabilities']} "
              f"mlx={out['selected_mlx']['mlx_version']} mlx_lm={out['selected_mlx']['mlx_lm_version']} "
              f"mlx_vlm={out['selected_mlx']['mlx_vlm_version']}")
    else:
        print("selected MLX      : NONE (MLX rows will be recorded unavailable; ours-side still measured)")
    print("Ours commands:")
    for c in out["ours_commands"]:
        print(f"  [{c['case']}/{c['mode']}] will_run={c['will_run']} :: {c['command']}")
    print("MLX commands:")
    for c in out["mlx_commands"]:
        print(f"  [{c['case']}/{c['mode']} bs={c['draft_block_size']}] will_run={c['will_run']} :: {c['command']}"
              + (f"  # {c['reason']}" if c["reason"] else ""))
    print(DRY_RUN_MARK + " " + json.dumps(out, separators=(",", ":"), default=str))


STAGE10_CHANGES = [
    "Ours now uses Stage 10 T19 chunked prefill (C=512 default for M>512 multiples of 256) + T21 OTF ternary->int8 W8A8 MPP prefill (pp512/pp2048/pp4096) and T20 MTP prefill tail-only; MLX runtime is unchanged from Stage 9.",
    "MLX prefill caveat (mlx_vlm 0.7.4 applies lm_head over the full prefill hidden sequence instead of last-token only) still applies; prompt ids, untimed warmup per worker and forced-max_new EOS-disabled methodology are unchanged for apples-to-apples.",
    "New Stage 10 8K cases: pp8192 (max_new 8, max_seq 12288) and pos8192 base/MTP (max_new 32, max_seq 12288), matching daemon suites bonsai2_pp8192 / bonsai2_pos8192_base / bonsai2_pos8192_mtp. MLX 8K rows that OOM/timeout are recorded per-row as status=error with the message and shown as N/A in summary/chart.",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T24/T15 standalone MLX vs ours long-context benchmark (no engine edits)")
    ap.add_argument("--dry-run", action="store_true", help="discover env/paths and print planned commands only")
    ap.add_argument("--repeats", type=int, default=1, help="repeats per case (default 1)")
    ap.add_argument("--tag", default="stage10",
                    help="artifact tag: writes .research/mlx_<tag>_{results.json,results.csv,summary.md,comparison.png} "
                         "(default stage10; --tag stage9 reproduces the legacy Stage 9 filenames)")
    ap.add_argument("--skip-8192", action="store_true",
                    help="omit Stage 10 8K cases (pp8192 / pos8192 base+MTP)")
    ap.add_argument("--include-8192", action="store_true",
                    help="include 8K cases (default for stage10; overrides --skip-8192)")
    ap.add_argument("--ours-bin", default=str(REPO_ROOT / "build/bonsai2_llm"))
    ap.add_argument("--model", default=str(REPO_ROOT / DEFAULT_MODEL_REL))
    ap.add_argument("--mtp", default=str(REPO_ROOT / DEFAULT_MTP_REL))
    ap.add_argument("--mlx-pack", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / ".research"))
    ap.add_argument("--mlx-mtp-block-sizes", default="2,3",
                    help="comma-separated MLX MTP draft_block_size values (default 2,3 -> K=1,K=2)")
    ap.add_argument("--skip-ours", action="store_true")
    ap.add_argument("--skip-mlx", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800.0, help="per-run timeout seconds")
    ap.add_argument("--json-only", action="store_true", help="skip markdown/chart rendering")
    # hidden worker modes
    ap.add_argument("--mlx-probe", action="store_true")
    ap.add_argument("--mlx-worker", action="store_true")
    ap.add_argument("--render-chart-from", default=None)
    ap.add_argument("--chart-out", default=None)
    ap.add_argument("--pack", default=None)
    ap.add_argument("--runtime-dir", default=None)
    ap.add_argument("--case-id", default="")
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--mode", default="base")
    ap.add_argument("--draft-block-size", type=int, default=None)
    ap.add_argument("--import-shim", action="store_true")
    args = ap.parse_args(argv)

    # ---- hidden mode: chart-only renderer ----
    if args.render_chart_from:
        payload = json.loads(pathlib.Path(args.render_chart_from).read_text(encoding="utf-8"))
        payload_meta = payload.get("meta", {}) or {}
        chart_tag = payload_meta.get("tag") or args.tag or "stage9"
        out = pathlib.Path(args.chart_out or (pathlib.Path(args.render_chart_from).parent
                                              / f"mlx_{chart_tag}_comparison.png"))
        ok = render_chart(payload.get("summary", {}), payload.get("results", []), out, payload_meta)
        return 0 if ok else 1

    # ---- hidden worker modes ----
    if args.mlx_probe:
        if not args.pack:
            print(MLX_PROBE_MARK + " " + json.dumps({"ok": False, "error": "--pack required"}))
            return 0
        return mlx_probe(args)
    if args.mlx_worker:
        if not args.pack:
            print(MLX_RESULT_MARK + " " + json.dumps({"status": "error", "error": "--pack required"}))
            return 0
        return mlx_worker(args)

    # ---- main / dry-run ----
    ours_bin = pathlib.Path(args.ours_bin).expanduser()
    # If running from a linked worktree whose build/ is not populated yet, fall back to the
    # main repository's build binary (only when the default path was used and is missing).
    if (not ours_bin.exists()) and args.ours_bin == str(REPO_ROOT / "build/bonsai2_llm"):
        try:
            gp = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10)
            common = gp.stdout.strip()
            if common:
                common_path = pathlib.Path(common)
                if not common_path.is_absolute():
                    common_path = (REPO_ROOT / common_path).resolve()
                main_root = common_path.parent
                cand = main_root / "build/bonsai2_llm"
                if cand.exists():
                    ours_bin = cand
        except Exception:
            pass
    model = pathlib.Path(args.model).expanduser()
    mtp = pathlib.Path(args.mtp).expanduser()
    out_dir = pathlib.Path(args.out_dir).expanduser()
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.tag or "stage10").strip()) or "stage10"
    skip_8192 = bool(args.skip_8192) and not bool(args.include_8192)
    cases = select_cases(skip_8192)
    json_path = out_dir / f"mlx_{tag}_results.json"
    csv_path = out_dir / f"mlx_{tag}_results.csv"
    md_path = out_dir / f"mlx_{tag}_summary.md"
    png_path = out_dir / f"mlx_{tag}_comparison.png"
    try:
        block_sizes = [int(x.strip()) for x in str(args.mlx_mtp_block_sizes).split(",") if x.strip()]
    except ValueError:
        block_sizes = [2]
    if not block_sizes:
        block_sizes = [2]

    pack = find_mlx_pack(args.mlx_pack)
    overlay_dir, overlay_src = (None, None)
    probes, selected = [], None
    if pack is not None and not args.skip_mlx:
        overlay_dir, overlay_src = discover_mlx_lm_overlay()
        if overlay_dir:
            import atexit
            atexit.register(shutil.rmtree, overlay_dir, True)
        try:
            probes = probe_mlx_candidates(SCRIPT_PATH, pack, overlay_dir, timeout=min(args.timeout, 120.0))
        except Exception as e:
            probes = [{"python": None, "ok": False, "capabilities": {},
                       "error": f"probe phase failed: {type(e).__name__}: {e}"}]
        selected = choose_mlx_candidate(probes)

    jobs = plan_mlx_jobs(block_sizes, cases)

    if args.dry_run:
        try:
            print_dry_run(args, ours_bin, model, mtp, pack, overlay_dir, overlay_src,
                          probes, selected, jobs, cases=cases, tag=tag, skip_8192=skip_8192)
        finally:
            if overlay_dir:
                shutil.rmtree(overlay_dir, ignore_errors=True)
        return 0

    mac_ver_tuple = platform.mac_ver()
    mac_ver_str = ""
    if mac_ver_tuple:
        # platform.mac_ver() -> (release: str, versioninfo: tuple, machine: str)
        parts = [str(mac_ver_tuple[0])] if mac_ver_tuple[0] else []
        if len(mac_ver_tuple) > 2 and mac_ver_tuple[2]:
            parts.append(str(mac_ver_tuple[2]))
        mac_ver_str = " ".join(parts)
    meta = {
        "task": task_name_for_tag(tag),
        "tag": tag,
        "script": "scripts/bench_mlx_stage9.py",
        "skip_8192": skip_8192,
        "outputs": {
            "json": str(json_path),
            "csv": str(csv_path),
            "summary_md": str(md_path),
            "comparison_png": str(png_path),
        },
        "stage_changes": STAGE10_CHANGES if tag != "stage9" else [],
        "generated_at": now_iso(),
        "repo_root": str(REPO_ROOT),
        "git_head": git_head(REPO_ROOT),
        "host": {
            "machine": str(platform.machine()),
            "mac_ver": mac_ver_str,
            "system": str(platform.system()),
            "release": str(platform.release()),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
        },
        "ours_bin": str(ours_bin),
        "ours_bin_exists": ours_bin.exists(),
        "model": str(model),
        "mtp_model": str(mtp),
        "prompt_formula": "((i*1103515245+12345)%50000)+100",
        "cases": cases,
        "repeats": max(1, args.repeats),
        "mlx_mtp_block_sizes": block_sizes,
        "mlx_pack": str(pack) if pack else None,
        "mlx": {
            "overlay_mlx_lm": overlay_src,
            "selected": (
                {"python": selected.get("python"), "mlx_version": selected.get("mlx_version"),
                 "mlx_lm_version": selected.get("mlx_lm_version"),
                 "mlx_vlm_version": selected.get("mlx_vlm_version"),
                 "python_version": selected.get("python_version"),
                 "numpy_version": selected.get("numpy_version"),
                 "scipy_shim_used": selected.get("scipy_shim_used"),
                 "capabilities": selected.get("capabilities", {}),
                 "errors": selected.get("errors", {})}
                if selected else None
            ),
            "probes": probes,
        },
        "notes": NOTES,
    }

    rows: list[dict] = []
    repeats = max(1, args.repeats)

    # ---- ours ----
    if not args.skip_ours:
        for rep in range(1, repeats + 1):
            for case in cases:
                for mode in case["modes"]:
                    row = run_ours_case(ours_bin, model, mtp, case, mode, rep, args.timeout)
                    rows.append(row)
                    print(f"[ours] {case['case']:8s} {mode:4s} rep{rep}: status={row['status']} "
                          f"prefill={fmt(row.get('prefill_tok_s'), 1)} tok/s ttft={fmt(row.get('ttft_ms'), 1)}ms "
                          f"decode_wall={fmt(row.get('decode_wall_tok_s'), 1)} gpu={fmt(row.get('decode_gpu_tok_s'), 1)} "
                          f"load={fmt(row.get('load_s'), 2)}s rss={fmt(gb(row.get('max_rss_bytes')), 2)}GB", flush=True)

    # ---- mlx ----
    if not args.skip_mlx:
        if pack is None:
            diag = "MLX pack not found (HF cache snapshot prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit missing)"
            for case, mode, bs in jobs:
                for rep in range(1, repeats + 1):
                    rows.append(make_unavailable_mlx_row(case, mode, bs, rep, diag))
        elif selected is None:
            diag = "no MLX-capable python discovered; probe summary: " + json.dumps(
                [{"python": p.get("python"), "ok": p.get("ok"),
                  "errors": {k: tail(str(v), 140) for k, v in (p.get("errors") or {}).items()}}
                 for p in probes], separators=(",", ":"))[:900]
            for case, mode, bs in jobs:
                for rep in range(1, repeats + 1):
                    rows.append(make_unavailable_mlx_row(case, mode, bs, rep, diag))
        else:
            sel_py = selected.get("python")
            sel_caps = selected.get("capabilities", {})
            if not sel_caps.get("base_vlm"):
                diag = "selected MLX python lacks base_vlm capability: " + json.dumps(sel_caps)
                for case, mode, bs in jobs:
                    for rep in range(1, repeats + 1):
                        rows.append(make_unavailable_mlx_row(case, mode, bs, rep, diag))
            else:
                mtp_ok = bool(sel_caps.get("mtp"))
                mtp_err = tail(str((selected.get("errors") or {}).get("mtp_artifact")
                                   or (selected.get("errors") or {}).get("mlx_vlm.qwen3_5_mtp") or ""), 300)
                for rep in range(1, repeats + 1):
                    for case, mode, bs in jobs:
                        if mode == "mtp" and not mtp_ok:
                            diag = ("MLX MTP unavailable in current environment (bundled MTP path requires "
                                    "mlx_vlm drafter + mtp_artifact + safetensors.safe_open): " + (mtp_err or "capability false"))
                            rows.append(make_unavailable_mlx_row(case, mode, bs, rep, diag))
                            print(f"[mlx ] {case['case']:8s} {mode:4s} bs={bs}: unavailable ({tail(diag, 120)})", flush=True)
                            continue
                        row = run_mlx_case(SCRIPT_PATH, sel_py, overlay_dir, pack, case, mode, bs, rep, args.timeout)
                        rows.append(row)
                        print(f"[mlx ] {case['case']:8s} {mode:4s} bs={bs} rep{rep}: status={row['status']} "
                              f"prefill={fmt(row.get('prefill_tok_s'), 1)} tok/s ttft={fmt(row.get('ttft_ms'), 1)}ms "
                              f"decode_wall={fmt(row.get('decode_wall_tok_s'), 1)} "
                              f"load={fmt(row.get('load_s'), 2)}s rss={fmt(gb(row.get('max_rss_bytes')), 2)}GB"
                              + (f" err={tail(str(row.get('error')), 120)}" if row.get("error") else ""), flush=True)

    summary = build_summary(rows, meta)

    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {"meta": meta, "summary": summary, "results": rows}
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    write_csv(csv_path, rows)
    write_summary_md(md_path, meta, summary, rows)
    print(f"WROTE {json_path}")
    print(f"WROTE {csv_path}")
    print(f"WROTE {md_path}")

    if not args.json_only:
        ok = render_chart_with_fallback(SCRIPT_PATH, summary, rows, meta, png_path, json_path, tag=tag)
        if ok:
            print(f"WROTE {png_path}")
        else:
            print(f"WARN chart not written: {png_path}")

    if overlay_dir:
        shutil.rmtree(overlay_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
