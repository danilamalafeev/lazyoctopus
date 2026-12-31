#!/usr/bin/env python3
"""Live side-by-side Rich TUI for Metal AsyncReasoning (Thinker + Writer + Mid-Flight Injection)."""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import queue
import select
import subprocess
import sys
import termios
import textwrap
import threading
import time
import tty
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "scripts" / "data" / "math500_25.json"
DEFAULT_PROMPT = (
    "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
    "Convert the point $(0,3)$ in rectangular coordinates to polar coordinates. "
    "Enter your answer in the form $(r,\\theta),$ where $r > 0$ and $0 \\le \\theta < 2\\pi.$"
)


def discover_model(profile: str, override: Optional[str]) -> str:
    if override:
        return override
    candidates = (
        ["models/bonsai-2.5-27b-v2.bq35", "models/bonsai-2.5-27b.bq35"]
        if profile == "27b"
        else ["models/bonsai-2-4b.bq35"]
    )
    for rel in candidates:
        p = REPO_ROOT / rel
        if p.exists():
            return str(p)
    return str(REPO_ROOT / candidates[0])


def discover_tokenizer(profile: str, override: Optional[str]) -> str:
    if override:
        return override
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    patterns = (
        [
            f"{hub}/models--prism-ml--Ternary-Bonsai-2.5-27B*/snapshots/*/tokenizer.json",
            f"{hub}/models--prism-ml--Ternary-Bonsai-*/snapshots/*/tokenizer.json",
        ]
        if profile == "27b"
        else [
            f"{hub}/models--prism-ml--Ternary-Bonsai-2-4B*/snapshots/*/tokenizer.json",
            f"{hub}/models--prism-ml--Ternary-Bonsai-*/snapshots/*/tokenizer.json",
        ]
    )
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[-1]
    return ""


def format_bytes(n: int) -> str:
    if n == 0:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} TB"


def tail_visual(text: str, width: int, max_lines: int) -> str:
    width = max(20, width)
    max_lines = max(1, max_lines)
    if not text:
        return ""
    rows: list[str] = []
    for raw_line in text.splitlines() or [""]:
        if not raw_line:
            rows.append("")
        else:
            wrapped = textwrap.wrap(
                raw_line,
                width=width,
                replace_whitespace=False,
                drop_whitespace=False,
                break_long_words=True,
                break_on_hyphens=False,
            )
            rows.extend(wrapped or [""])
    if text.endswith("\n"):
        rows.append("")
    return "\n".join(rows[-max_lines:])


@dataclasses.dataclass
class DemoState:
    prompt: str
    model_name: str = ""
    state: str = "init"
    thinker_text: str = ""
    writer_text: str = ""
    thinker_tokens: int = 0
    writer_tokens: int = 0
    steps: int = 0
    ttfa_ms: Optional[float] = None
    ttft_thinker_ms: Optional[float] = None
    elapsed_ms: float = 0.0
    start_wall: float = dataclasses.field(default_factory=time.monotonic)
    kv_rss_mb: float = 0.0
    kv_overhead_mb: float = 0.0
    peak_rss_mb: float = 0.0
    kv_bytes_copied: int = 0
    mode_checks: int = 0
    mode_yes: int = 0
    mode_no: int = 0
    injections: int = 0
    tok_s: float = 0.0
    writer_tok_s: float = 0.0
    thinker_tok_s: float = 0.0
    injected_records: list[tuple[int, str, str]] = dataclasses.field(default_factory=list)
    event_log: list[str] = dataclasses.field(default_factory=list)
    done: bool = False
    eos: bool = False
    error: Optional[str] = None
    input_active: bool = False
    input_buffer: str = ""
    interactive_enabled: bool = False
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock, repr=False)

    def apply_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type", "")
        with self.lock:
            if "kv_rss_mb" in ev and ev["kv_rss_mb"] is not None:
                self.kv_rss_mb = float(ev["kv_rss_mb"])
            if "kv_bytes_copied" in ev and ev["kv_bytes_copied"] is not None:
                self.kv_bytes_copied = int(ev["kv_bytes_copied"])
            if "elapsed_ms" in ev and ev["elapsed_ms"] is not None:
                self.elapsed_ms = float(ev["elapsed_ms"])
            if etype == "init":
                self.model_name = str(ev.get("model") or self.model_name)
                self.state = "thinker_only"
                self.event_log.append(
                    f"[init] model={os.path.basename(self.model_name) or 'server'} "
                    f"kv_rss={self.kv_rss_mb:.1f} MB kv_copied={format_bytes(self.kv_bytes_copied)}"
                )
            elif etype == "token":
                stream = ev.get("stream", "")
                piece = str(ev.get("text", ""))
                self.steps = max(self.steps, int(ev.get("step", self.steps)))
                if ev.get("state"):
                    self.state = str(ev["state"])
                if ev.get("ttfa_ms") is not None and float(ev["ttfa_ms"]) >= 0:
                    self.ttfa_ms = float(ev["ttfa_ms"])
                if stream == "thinker":
                    self.thinker_text += piece
                    self.thinker_tokens += 1
                    if self.ttft_thinker_ms is None and self.elapsed_ms > 0:
                        self.ttft_thinker_ms = self.elapsed_ms
                elif stream == "writer":
                    self.writer_text += piece
                    self.writer_tokens += 1
                    if self.ttfa_ms is None and self.elapsed_ms > 0:
                        self.ttfa_ms = self.elapsed_ms
                sec = max(self.elapsed_ms / 1000.0, time.monotonic() - self.start_wall, 1e-3)
                self.thinker_tok_s = self.thinker_tokens / sec
                self.writer_tok_s = self.writer_tokens / sec
                self.tok_s = (self.thinker_tokens + self.writer_tokens) / sec
            elif etype == "mode_switch":
                step = int(ev.get("step", self.steps))
                cont = bool(ev.get("continue_writing", False))
                yes_s = float(ev.get("yes_score", 0.0))
                no_s = float(ev.get("no_score", 0.0))
                if ev.get("state"):
                    self.state = str(ev["state"])
                self.mode_checks += 1
                self.mode_yes += 1 if cont else 0
                self.mode_no += 0 if cont else 1
                verdict = "YES (WRITE)" if cont else "NO (THINK)"
                self.event_log.append(
                    f"step {step:4d} | yes={yes_s:+.3f} no={no_s:+.3f} -> {verdict} [{self.state.upper()}]"
                )
            elif etype == "user_injected":
                step = int(ev.get("step", self.steps))
                target = str(ev.get("target", "input"))
                text = str(ev.get("text", ""))
                toks = int(ev.get("tokens", 0))
                self.injections += 1
                self.injected_records.append((step, target, text))
                self.event_log.append(
                    f"step {step:4d} | INJECT({target}, +{toks} tok, {format_bytes(self.kv_bytes_copied)} copied): {text}"
                )
            elif etype == "done":
                self.done = True
                self.eos = bool(ev.get("eos", False))
                self.steps = int(ev.get("steps", self.steps))
                if ev.get("ttfa_ms") is not None:
                    self.ttfa_ms = float(ev["ttfa_ms"])
                if ev.get("ttft_thinker_ms") is not None:
                    self.ttft_thinker_ms = float(ev["ttft_thinker_ms"])
                if ev.get("total_wall_ms") is not None:
                    self.elapsed_ms = float(ev["total_wall_ms"])
                self.thinker_tokens = int(ev.get("thinker_tokens", self.thinker_tokens))
                self.writer_tokens = int(ev.get("writer_tokens", self.writer_tokens))
                self.tok_s = float(ev.get("tok_s", self.tok_s))
                self.writer_tok_s = float(ev.get("writer_tok_s", self.writer_tok_s))
                sec = max(self.elapsed_ms / 1000.0, 1e-3)
                self.thinker_tok_s = self.thinker_tokens / sec
                self.mode_checks = int(ev.get("mode_checks", self.mode_checks))
                self.mode_yes = int(ev.get("mode_yes", self.mode_yes))
                self.mode_no = int(ev.get("mode_no", self.mode_no))
                self.injections = int(ev.get("injections", self.injections))
                self.kv_overhead_mb = float(ev.get("kv_overhead_mb", self.kv_overhead_mb))
                self.peak_rss_mb = float(ev.get("peak_rss_mb", self.peak_rss_mb))
                if ev.get("writer_text") and not self.writer_text:
                    self.writer_text = str(ev["writer_text"])
                if ev.get("thinker_text") and not self.thinker_text:
                    self.thinker_text = str(ev["thinker_text"])
                self.state = "done"
                self.event_log.append(
                    f"[done] steps={self.steps} ttfa={self.ttfa_ms or 0:.0f}ms "
                    f"wall={self.elapsed_ms/1000.0:.2f}s tok/s={self.tok_s:.1f} "
                    f"kv_copied={format_bytes(self.kv_bytes_copied)}"
                )
            elif etype == "error":
                self.error = str(ev.get("message", "Unknown error"))
                self.state = "error"
                self.done = True
                self.event_log.append(f"[error] {self.error}")


STATE_STYLES = {
    "init": ("INIT", "bold white on grey37"),
    "thinker_only": ("THINKER_ONLY", "bold black on yellow"),
    "thinker_and_writer": ("THINKER_AND_WRITER", "bold black on green"),
    "writer_only": ("WRITER_ONLY", "bold white on blue"),
    "done": ("DONE", "bold black on cyan"),
    "error": ("ERROR", "bold white on red"),
}


def build_layout(st: DemoState, console: Console) -> Layout:
    w = max(80, console.size.width)
    h = max(24, console.size.height)
    with st.lock:
        state_key = st.state.lower()
        badge_label, badge_style = STATE_STYLES.get(state_key, (state_key.upper(), "bold magenta"))
        ttfa_str = f"{st.ttfa_ms:.0f} ms" if st.ttfa_ms is not None else "waiting..."
        kv_copied_str = f"{format_bytes(st.kv_bytes_copied)} KV copied"
        kv_copied_style = "bold bright_green" if st.kv_bytes_copied == 0 else "bold red"

        header = Table.grid(expand=True, padding=(0, 1))
        for _ in range(8):
            header.add_column(no_wrap=True)
        header.add_row(
            Text(f" {badge_label} ", style=badge_style),
            Text(f"TTFA: {ttfa_str}", style="bold cyan"),
            Text(f"Thinker: {st.thinker_tok_s:.1f} tok/s", style="yellow"),
            Text(f"Writer: {st.writer_tok_s:.1f} tok/s", style="green"),
            Text(f"Total: {st.tok_s:.1f} tok/s", style="bold white"),
            Text(f"KV RSS: {st.kv_rss_mb:.1f} MB", style="magenta"),
            Text(kv_copied_str, style=kv_copied_style),
            Text(f"Injections: {st.injections}", style="bold cyan"),
        )

        prompt_txt = Text(st.prompt.strip(), style="white")
        for step, target, inj in st.injected_records:
            prompt_txt.append(f"\n[INJECT @step {step} -> {target}] ", style="bold cyan")
            prompt_txt.append(inj, style="cyan")
        if st.input_active:
            prompt_txt.append("\n[TYPE INJECTION + Enter] > ", style="bold bright_cyan")
            prompt_txt.append(st.input_buffer + "█", style="bright_cyan")

        col_w = max(28, (w // 2) - 4)
        body_h = max(8, h - 16)
        thinker_view = tail_visual(st.thinker_text, col_w, body_h)
        writer_view = tail_visual(st.writer_text, col_w, max(4, body_h - 6))
        preview_tail = tail_visual(st.thinker_text, col_w, 2) or "(awaiting thinker thoughts...)"
        preview_txt = Text()
        preview_txt.append("Shared Thinker Context ", style="bold yellow")
        preview_txt.append(f"({kv_copied_str} | checks={st.mode_checks} Y:{st.mode_yes}/N:{st.mode_no})\n", style="dim")
        preview_txt.append(preview_tail, style="italic dim yellow")

        log_lines = st.event_log[-5:] or ["Waiting for events from Metal AsyncReasoning engine..."]
        log_txt = Text("\n".join(log_lines), style="white")
        if st.interactive_enabled and not st.done:
            log_txt.append("\nHint: press 'i' or type a correction + Enter to inject mid-flight (Esc cancels, Ctrl+C quits)", style="dim cyan")

        thinker_title = f"THINKER (<think>) — {st.thinker_tokens} tok | step {st.steps}"
        writer_title = f"WRITER (Final Answer) — {st.writer_tokens} tok | TTFA {ttfa_str}"
        model_label = os.path.basename(st.model_name) if st.model_name else "AsyncReasoning"

    root = Layout()
    root.split_column(
        Layout(Panel(header, title=f"Metal AsyncReasoning — {model_label}", border_style="bright_blue"), name="top", size=3),
        Layout(Panel(prompt_txt, title="Prompt & Mid-Flight User Corrections", border_style="cyan"), name="prompt", size=5),
        Layout(name="main", ratio=1),
        Layout(Panel(log_txt, title="Mode-Switch & Injection Log", border_style="magenta"), name="log", size=7),
    )
    right = Layout(name="right")
    right.split_column(
        Layout(Panel(preview_txt, title="Shared Thinker Preview (Zero-Copy Virtual KV)", border_style="dim yellow"), size=5),
        Layout(Panel(Text(writer_view or "(writer starts streaming once thinker is ready...)"), title=writer_title, border_style="green"), ratio=1),
    )
    root["main"].split_row(
        Layout(Panel(Text(thinker_view or "(thinking...)"), title=thinker_title, border_style="yellow"), name="left", ratio=1),
        right,
    )
    return root


def _parse_json_line(line: str) -> Optional[dict[str, Any]]:
    s = line.strip()
    if not s:
        return None
    if s.startswith("data:"):
        s = s[5:].strip()
        if not s or s == "[DONE]":
            return None
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def run_cli_backend(
    args: argparse.Namespace,
    st: DemoState,
    inject_q: "queue.Queue[tuple[str, str]]",
    stop_evt: threading.Event,
) -> None:
    cmd = [
        args.binary,
        "--model", args.model,
        "--tokenizer", args.tokenizer,
        "--async-reasoning",
        "--prompt", st.prompt,
        "--max-new", str(args.budget),
        "--max-seq", str(args.max_seq),
        "--ar-check-interval", str(args.check_interval),
        "--ar-events",
    ]
    if not args.no_interactive:
        cmd.append("--ar-interactive")
    for spec in args.inject_at or []:
        cmd.extend(["--ar-inject", spec])

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        st.apply_event({"type": "error", "message": f"Failed to launch {args.binary}: {exc}"})
        return

    def pump_injections() -> None:
        while not stop_evt.is_set() and proc.poll() is None:
            try:
                text, _target = inject_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if proc.stdin is not None:
                try:
                    proc.stdin.write(f"INJECT:{text}\n")
                    proc.stdin.flush()
                except OSError:
                    break

    inj_thread = threading.Thread(target=pump_injections, daemon=True)
    inj_thread.start()

    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if stop_evt.is_set():
                break
            ev = _parse_json_line(line)
            if ev is not None:
                st.apply_event(ev)
        rc = proc.wait()
        if rc != 0 and not st.done and not stop_evt.is_set():
            err_tail = (proc.stderr.read() if proc.stderr else "").strip()[-400:]
            st.apply_event({"type": "error", "message": f"bonsai2_llm exited {rc}: {err_tail}"})
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        if not st.done:
            st.apply_event({"type": "done"})


def run_server_backend(
    args: argparse.Namespace,
    st: DemoState,
    inject_q: "queue.Queue[tuple[str, str]]",
    stop_evt: threading.Event,
) -> None:
    base = args.server_url.rstrip("/")
    comp_url = f"{base}/v1/async_reasoning/completions"
    inj_url = f"{base}/v1/async_reasoning/inject"

    def pump_injections() -> None:
        while not stop_evt.is_set() and not st.done:
            try:
                text, target = inject_q.get(timeout=0.1)
            except queue.Empty:
                continue
            payload = json.dumps({"text": text, "target": target}).encode("utf-8")
            req = urllib.request.Request(
                inj_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    resp.read()
            except urllib.error.URLError as exc:
                with st.lock:
                    st.event_log.append(f"[inject error] {exc}")

    inj_thread = threading.Thread(target=pump_injections, daemon=True)
    inj_thread.start()

    body: dict[str, Any] = {
        "prompt": st.prompt,
        "max_tokens": args.budget,
        "max_new": args.budget,
        "check_interval": args.check_interval,
        "stream": True,
    }
    if args.inject_at:
        body["inject_at"] = list(args.inject_at)

    req = urllib.request.Request(
        comp_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                if stop_evt.is_set():
                    break
                ev = _parse_json_line(raw.decode("utf-8", errors="replace"))
                if ev is not None:
                    st.apply_event(ev)
    except Exception as exc:
        if not stop_evt.is_set():
            st.apply_event({"type": "error", "message": f"Server stream failed: {exc}"})
    finally:
        if not st.done:
            st.apply_event({"type": "done"})


def start_stdin_reader(
    st: DemoState,
    inject_q: "queue.Queue[tuple[str, str]]",
    target: str,
    stop_evt: threading.Event,
) -> Optional[threading.Thread]:
    if not sys.stdin.isatty():
        return None
    fd = sys.stdin.fileno()
    try:
        old_attrs = termios.tcgetattr(fd)
    except termios.error:
        return None

    with st.lock:
        st.interactive_enabled = True

    def reader() -> None:
        try:
            tty.setcbreak(fd)
            while not stop_evt.is_set() and not st.done:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                ch = os.read(fd, 1).decode("utf-8", errors="ignore")
                if not ch:
                    break
                if ch == "\x03":  # Ctrl+C
                    stop_evt.set()
                    break
                with st.lock:
                    if not st.input_active:
                        if ch in ("i", "I"):
                            st.input_active = True
                            st.input_buffer = ""
                        elif ch.isprintable() and ch not in ("\r", "\n"):
                            st.input_active = True
                            st.input_buffer = ch
                    else:
                        if ch in ("\r", "\n"):
                            msg = st.input_buffer.strip()
                            st.input_active = False
                            st.input_buffer = ""
                            if msg:
                                inject_q.put((msg, target))
                                st.event_log.append(f"[queued inject -> {target}] {msg}")
                        elif ch == "\x1b":  # Esc
                            st.input_active = False
                            st.input_buffer = ""
                        elif ch in ("\x7f", "\b"):
                            st.input_buffer = st.input_buffer[:-1]
                        elif ch.isprintable():
                            st.input_buffer += ch
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            except termios.error:
                pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    return t


def load_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return args.prompt
    ds_path = Path(args.dataset_json)
    if ds_path.exists():
        try:
            rows = json.loads(ds_path.read_text(encoding="utf-8"))
            if isinstance(rows, list) and rows:
                row = rows[args.problem_idx % len(rows)]
                return (
                    "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
                    + str(row["problem"])
                )
        except Exception:
            pass
    return DEFAULT_PROMPT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Rich TUI for Metal AsyncReasoning")
    p.add_argument("--profile", choices=("4b", "27b"), default="4b")
    p.add_argument("--model", default=None, help="Path to .bq35 model (overrides --profile)")
    p.add_argument("--tokenizer", default=None, help="Path to tokenizer.json")
    p.add_argument("--binary", default=str(REPO_ROOT / "build" / "bonsai2_llm"))
    p.add_argument("--server-url", default=None, help="Use HTTP SSE server instead of CLI subprocess")
    p.add_argument("--prompt", default=None, help="Custom prompt text")
    p.add_argument("--dataset-json", default=str(DEFAULT_DATASET))
    p.add_argument("--problem-idx", type=int, default=0)
    p.add_argument("--budget", "--max-new", dest="budget", type=int, default=2048)
    p.add_argument("--max-seq", type=int, default=4096)
    p.add_argument("--check-interval", type=int, default=20)
    p.add_argument("--inject-at", action="append", default=[], help="Scripted injection <step>:<text>")
    p.add_argument("--inject-target", choices=("input", "thinker"), default="input")
    p.add_argument("--no-interactive", action="store_true")
    p.add_argument("--refresh-hz", type=float, default=12.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.model = discover_model(args.profile, args.model)
    args.tokenizer = discover_tokenizer(args.profile, args.tokenizer)
    prompt = load_prompt(args)
    st = DemoState(prompt=prompt, model_name=args.model)
    inject_q: "queue.Queue[tuple[str, str]]" = queue.Queue()
    stop_evt = threading.Event()
    console = Console()

    worker_fn = run_server_backend if args.server_url else run_cli_backend
    worker = threading.Thread(target=worker_fn, args=(args, st, inject_q, stop_evt), daemon=True)
    worker.start()

    stdin_thread: Optional[threading.Thread] = None
    if not args.no_interactive:
        stdin_thread = start_stdin_reader(st, inject_q, args.inject_target, stop_evt)

    refresh_dt = 1.0 / max(1.0, args.refresh_hz)
    try:
        with Live(build_layout(st, console), console=console, screen=True, auto_refresh=False) as live:
            while not stop_evt.is_set():
                live.update(build_layout(st, console), refresh=True)
                if st.done:
                    break
                time.sleep(refresh_dt)
            live.update(build_layout(st, console), refresh=True)
            if st.done and not stop_evt.is_set():
                time.sleep(0.5)
    except KeyboardInterrupt:
        stop_evt.set()
    finally:
        stop_evt.set()
        worker.join(timeout=3.0)
        if stdin_thread is not None:
            stdin_thread.join(timeout=1.0)

    if st.error:
        console.print(f"[bold red]Error:[/bold red] {st.error}")
        return 1
    console.print(
        f"[bold green]Done.[/bold green] TTFA={st.ttfa_ms or 0:.0f} ms | "
        f"Wall={st.elapsed_ms/1000.0:.2f} s | Thinker={st.thinker_tokens} tok | "
        f"Writer={st.writer_tokens} tok | Total={st.tok_s:.1f} tok/s | "
        f"KV Copied={format_bytes(st.kv_bytes_copied)} | Injections={st.injections}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
