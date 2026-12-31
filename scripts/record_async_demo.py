#!/usr/bin/env python3
"""Render a real 1:1 wall-clock AsyncReasoning JSONL trace into a Nordic-matte 1080p60 MP4 + GIF."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 60
FONT_PATH = "/System/Library/Fonts/Menlo.ttc"

# Nordic matte editorial palette
BG = (12, 14, 16)            # #0c0e10 matte charcoal
PANEL_BG = (15, 18, 21)      # subtle matte column surface
INJ_BG = (34, 18, 19)        # restrained berry-red tint (no glow)
GOLD_BG = (32, 27, 17)       # restrained brass tint for final answer/408
RULE = (42, 48, 56)          # #2a3038 1px hairline
IVORY = (232, 224, 208)      # #e8e0d0 warm ivory
GOLD = (223, 178, 86)        # #dfb256 brass gold
SAGE = (92, 156, 116)        # #5c9c74 spruce sage
SLATE = (140, 163, 184)      # #8ca3b8 frost slate
CRIMSON = (200, 75, 73)      # #c84b49 muted berry red
DIM = (98, 108, 120)         # muted metadata label
W_ONLY_COL = (164, 154, 136) # muted ivory for writer_only track

PROMPT_LABEL = 'What is 17 * 23? Put your final answer within \\boxed{}.'


def mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_PATH, size=size, index=1 if bold else 0)
    except OSError:
        return ImageFont.truetype(FONT_PATH, size=size, index=0)


def make_matte_bg() -> Image.Image:
    rng = np.random.default_rng(2026)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = BG[0]
    base[:, :, 1] = BG[1]
    base[:, :, 2] = BG[2]
    # Very subtle radial matte paper vignette (-2..+1.5 LSB)
    yy, xx = np.mgrid[0:H, 0:W]
    nx = (xx - W * 0.5) / (W * 0.65)
    ny = (yy - H * 0.48) / (H * 0.68)
    vig = np.clip(nx * nx + ny * ny, 0.0, 1.5)
    base -= vig[:, :, None] * 1.8
    # Fine monochrome print grain (fixed seed -> zero temporal strobing)
    grain = rng.normal(0.0, 1.55, size=(H, W, 1)).astype(np.float32)
    arr = np.clip(base + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    d = ImageDraw.Draw(img)
    # Static editorial column panels + 1px hairline rules
    d.rectangle([48, 166, 942, 938], fill=PANEL_BG, outline=RULE, width=1)
    d.rectangle([978, 166, 1872, 938], fill=PANEL_BG, outline=RULE, width=1)
    # Header divider & column header hairlines
    d.line([(48, 148), (1872, 148)], fill=RULE, width=1)
    d.line([(48, 206), (942, 206)], fill=RULE, width=1)
    d.line([(978, 206), (1872, 206)], fill=RULE, width=1)
    # Timeline divider & bottom hairline
    d.line([(48, 956), (1872, 956)], fill=RULE, width=1)
    d.line([(48, 1020), (1872, 1020)], fill=RULE, width=1)
    return img


def load_trace(path: Path) -> dict[str, Any]:
    evs: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            evs.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    init_ev = next((e for e in evs if e.get("type") == "init"), {})
    done_ev = next((e for e in evs if e.get("type") == "done"), {})
    tokens = [e for e in evs if e.get("type") == "token"]
    modes = [e for e in evs if e.get("type") == "mode_switch"]
    injects = [e for e in evs if e.get("type") == "user_injected"]
    total_ms = float(done_ev.get("total_wall_ms", tokens[-1]["elapsed_ms"] if tokens else 1000.0))

    # Build exact real-time state segments from token + mode_switch events
    state_pts: list[tuple[float, str]] = [(0.0, "thinker_only")]
    timeline_events: list[tuple[float, str, str]] = []
    for e in evs:
        t = float(e.get("elapsed_ms", 0.0))
        et = e.get("type")
        if et == "mode_switch":
            timeline_events.append((t, "mode", str(e.get("state", ""))))
        elif et == "user_injected":
            timeline_events.append((t, "inject", str(e.get("text", ""))))
        elif et == "token":
            timeline_events.append((t, "tok", str(e.get("state", ""))))
    timeline_events.sort(key=lambda x: x[0])
    for t, kind, val in timeline_events:
        if kind in ("mode", "tok") and val in ("thinker_only", "thinker_and_writer", "writer_only"):
            if state_pts[-1][1] != val:
                state_pts.append((t, val))

    # Record per-character metadata for Writer (for highlighting revised answer tokens)
    writer_events = [e for e in tokens if e.get("stream") == "writer"]
    thinker_events = [e for e in tokens if e.get("stream") == "thinker"]
    return {
        "init": init_ev,
        "done": done_ev,
        "tokens": tokens,
        "thinker_tokens": thinker_events,
        "writer_tokens": writer_events,
        "modes": modes,
        "injects": injects,
        "state_pts": state_pts,
        "total_ms": total_ms,
        "ttfa_ms": float(done_ev.get("ttfa_ms", -1.0)),
        "ttft_ms": float(done_ev.get("ttft_thinker_ms", -1.0)),
    }


def build_styled_lines(
    segments: list[tuple[str, str]], max_cols: int
) -> list[list[tuple[str, str]]]:
    """Word-wrap colored text segments [(text, tag), ...] into lines of <= max_cols chars."""
    lines: list[list[tuple[str, str]]] = [[]]
    cur_col = 0

    def push_piece(piece: str, tag: str) -> None:
        nonlocal cur_col
        if not piece:
            return
        if lines[-1] and lines[-1][-1][1] == tag:
            lines[-1][-1] = (lines[-1][-1][0] + piece, tag)
        else:
            lines[-1].append((piece, tag))
        cur_col += len(piece)

    for text, tag in segments:
        if tag == "BANNER":
            if lines[-1]:
                lines.append([])
                cur_col = 0
            lines[-1].append((text, "BANNER"))
            lines.append([])
            cur_col = 0
            continue
        raw_parts = text.split("\n")
        for pi, part in enumerate(raw_parts):
            if pi > 0:
                lines.append([])
                cur_col = 0
            i = 0
            n = len(part)
            while i < n:
                ch = part[i]
                if ch == " ":
                    j = i
                    while j < n and part[j] == " ":
                        j += 1
                    sp = part[i:j]
                    if cur_col + len(sp) <= max_cols:
                        push_piece(sp, tag)
                    elif cur_col > 0:
                        lines.append([])
                        cur_col = 0
                    i = j
                else:
                    j = i
                    while j < n and part[j] != " ":
                        j += 1
                    word = part[i:j]
                    if cur_col > 0 and cur_col + len(word) > max_cols:
                        lines.append([])
                        cur_col = 0
                    while len(word) > max_cols:
                        push_piece(word[:max_cols], tag)
                        lines.append([])
                        cur_col = 0
                        word = word[max_cols:]
                    push_piece(word, tag)
                    i = j
    return lines


def render_styled_column(
    d: ImageDraw.ImageDraw,
    lines: list[list[tuple[str, str]]],
    x0: int,
    y0: int,
    max_w: int,
    max_rows: int,
    line_h: int,
    font: ImageFont.FreeTypeFont,
    font_b: ImageFont.FreeTypeFont,
    tag_colors: dict[str, tuple[int, int, int]],
    cursor_color: tuple[int, int, int] | None,
    char_w: float,
) -> int:
    """Draw wrapped styled lines (auto-scrolling to bottom if > max_rows). Returns next y."""
    vis = lines[-max_rows:] if len(lines) > max_rows else lines
    if len(lines) > max_rows:
        # Subtle ellipsis rule hinting earlier content scrolled above
        d.text((x0, y0 - 15), "↑ earlier tokens", font=load_font(12), fill=DIM)
    y = y0
    last_x = x0
    last_y = y0
    for r_idx, row in enumerate(vis):
        if len(row) == 1 and row[0][1] == "BANNER":
            btxt = row[0][0]
            bh = line_h + 6
            d.rectangle([x0 - 4, y - 1, x0 + max_w + 4, y + bh - 3], fill=INJ_BG, outline=CRIMSON, width=1)
            d.rectangle([x0 - 4, y - 1, x0 - 1, y + bh - 3], fill=CRIMSON)
            d.text((x0 + 8, y + 3), btxt, font=font_b, fill=IVORY)
            y += bh + 4
            last_x = x0
            last_y = y
            continue
        cx = float(x0)
        for txt, tag in row:
            col = tag_colors.get(tag, IVORY)
            f = font_b if tag in ("GOLD_B", "SAGE_B") else font
            if tag == "GOLD_B":
                bw = d.textlength(txt, font=f)
                d.rectangle([int(cx) - 2, y - 1, int(cx + bw) + 2, y + line_h - 3], fill=GOLD_BG)
            d.text((int(cx), y), txt, font=f, fill=col)
            cx += d.textlength(txt, font=f)
        last_x = int(cx)
        last_y = y
        y += line_h
    if cursor_color is not None:
        d.rectangle([last_x + 2, last_y + 2, last_x + 4, last_y + line_h - 4], fill=cursor_color)
    return y


def tag_writer_segments(text: str, active_408: bool) -> list[tuple[str, str]]:
    """Highlight revised 17x24 / 408 / boxed{408} passages cleanly in sage/brass gold."""
    if not text:
        return []
    pivot_markers = ("However, the user requested", "Wait,")
    piv = -1
    for mk in pivot_markers:
        p = text.find(mk)
        if p != -1:
            piv = p
            break
    if piv == -1:
        return [(text, "IVORY")]
    segs: list[tuple[str, str]] = [(text[:piv], "IVORY_DIM")]
    tail = text[piv:]
    # Inside revised section: highlight `408` and `\boxed{408}` in brass gold, rest in spruce sage
    i = 0
    n = len(tail)
    while i < n:
        if tail.startswith("\\boxed{408}", i):
            segs.append(("\\boxed{408}", "GOLD_B"))
            i += len("\\boxed{408}")
        elif tail.startswith("408", i) and active_408:
            segs.append(("408", "GOLD_B"))
            i += 3
        elif tail.startswith("17 \\times 24", i):
            segs.append(("17 \\times 24", "SAGE_B"))
            i += len("17 \\times 24")
        elif tail.startswith("340 + 68", i):
            segs.append(("340 + 68", "SAGE_B"))
            i += len("340 + 68")
        else:
            j = i + 1
            while j < n and not tail.startswith("\\boxed{408}", j) and not (active_408 and tail.startswith("408", j)) and not tail.startswith("17 \\times 24", j) and not tail.startswith("340 + 68", j):
                j += 1
            segs.append((tail[i:j], "SAGE"))
            i = j
    return segs


def tag_thinker_segments(
    thinker_toks: list[dict[str, Any]],
    t_ms: float,
    inj_ev: dict[str, Any] | None,
) -> tuple[list[tuple[str, str]], bool]:
    """Assemble Thinker stream with inline crimson USER INJECT banner at exact step/timestamp."""
    segs: list[tuple[str, str]] = []
    inj_shown = False
    inj_t = float(inj_ev["elapsed_ms"]) if inj_ev else 1e18
    inj_step = int(inj_ev["step"]) if inj_ev else 10**9
    cur_buf: list[str] = []
    saw_408 = False

    def flush_buf() -> None:
        if not cur_buf:
            return
        raw = "".join(cur_buf)
        cur_buf.clear()
        idx = 0
        while idx < len(raw):
            p = raw.find("408", idx)
            if p == -1:
                segs.append((raw[idx:], "THINK"))
                break
            if p > idx:
                segs.append((raw[idx:p], "THINK"))
            segs.append(("408", "GOLD_B"))
            idx = p + 3

    for e in thinker_toks:
        et = float(e["elapsed_ms"])
        if et > t_ms:
            break
        if inj_ev and not inj_shown and (et >= inj_t or int(e["step"]) >= inj_step):
            flush_buf()
            banner = f"USER INJECT · step {inj_step} · {inj_t/1000.0:.2f}s · \"{inj_ev['text']}\""
            segs.append((banner, "BANNER"))
            inj_shown = True
        cur_buf.append(str(e["text"]))
        if "408" in "".join(cur_buf[-4:]):
            saw_408 = True
    flush_buf()
    if inj_ev and not inj_shown and t_ms >= inj_t:
        banner = f"USER INJECT · step {inj_step} · {inj_t/1000.0:.2f}s · \"{inj_ev['text']}\""
        segs.append((banner, "BANNER"))
    return segs, saw_408


def state_at_time(state_pts: list[tuple[float, str]], t_ms: float) -> str:
    cur = "thinker_only"
    for ts, st in state_pts:
        if ts <= t_ms:
            cur = st
        else:
            break
    return cur


class Renderer:
    def __init__(self, trace: dict[str, Any]) -> None:
        self.trace = trace
        self.bg = make_matte_bg()
        self.f_kicker = load_font(13, bold=False)
        self.f_title = load_font(22, bold=True)
        self.f_hero = load_font(44, bold=True)
        self.f_hero_u = load_font(16, bold=False)
        self.f_meta = load_font(15, bold=False)
        self.f_meta_b = load_font(15, bold=True)
        self.f_col_hdr = load_font(14, bold=True)
        self.f_col_tag = load_font(13, bold=False)
        self.f_body_t = load_font(16, bold=False)
        self.f_body_tb = load_font(16, bold=True)
        self.f_body_w = load_font(16, bold=False)
        self.f_body_wb = load_font(16, bold=True)
        self.f_log = load_font(13, bold=False)
        self.f_log_b = load_font(13, bold=True)
        self.f_time = load_font(13, bold=False)
        self.char_wt = self.f_body_t.getlength("M")
        self.char_ww = self.f_body_w.getlength("M")
        self.tag_cols_t = {"THINK": mix(SLATE, IVORY, 0.55), "GOLD_B": GOLD}
        self.tag_cols_w = {
            "IVORY": IVORY,
            "IVORY_DIM": mix(IVORY, DIM, 0.42),
            "SAGE": mix(SAGE, IVORY, 0.35),
            "SAGE_B": SAGE,
            "GOLD_B": GOLD,
        }

    def render_frame(self, t_ms: float) -> Image.Image:
        img = self.bg.copy()
        d = ImageDraw.Draw(img)
        tr = self.trace
        done_ev = tr["done"]
        total_ms = tr["total_ms"]
        is_done = t_ms >= total_ms
        t_eff = min(t_ms, total_ms)

        t_toks = [e for e in tr["thinker_tokens"] if float(e["elapsed_ms"]) <= t_eff]
        w_toks = [e for e in tr["writer_tokens"] if float(e["elapsed_ms"]) <= t_eff]
        modes_now = [e for e in tr["modes"] if float(e["elapsed_ms"]) <= t_eff]
        inj_ev = tr["injects"][0] if tr["injects"] else None
        inj_active = bool(inj_ev and t_eff >= float(inj_ev["elapsed_ms"]))
        inj_flash = 0.0
        if inj_active and inj_ev:
            dt_i = t_eff - float(inj_ev["elapsed_ms"])
            if 0.0 <= dt_i <= 850.0:
                inj_flash = math.exp(-dt_i / 320.0)

        cur_state = "done" if is_done else state_at_time(tr["state_pts"], t_eff)
        # Mode check momentary indicator (220ms subtle gold tick after each mode_switch)
        in_mode_chk = any(0.0 <= (t_eff - float(m["elapsed_ms"])) <= 220.0 for m in modes_now)
        if is_done:
            mode_lbl, mode_col = "COMPLETE", SAGE
        elif in_mode_chk:
            mode_lbl, mode_col = "MODE_CHK", GOLD
        elif cur_state == "thinker_and_writer":
            mode_lbl, mode_col = "THINK+WRITE", SAGE
        elif cur_state == "writer_only":
            mode_lbl, mode_col = "WRITE_ONLY", IVORY
        else:
            mode_lbl, mode_col = "THINK_ONLY", SLATE

        # Honest live combined tok/s (matches done["tok_s"] exactly once done)
        if is_done and "tok_s" in done_ev:
            tok_s = float(done_ev["tok_s"])
        elif t_eff > 150.0:
            tok_s = (len(t_toks) + len(w_toks)) / (t_eff / 1000.0)
        else:
            tok_s = 0.0

        # ── Top editorial hairline header ──────────────────────────────────────
        d.text((48, 34), "bonsai-2.5-27b-v2  ·  AsyncReasoning  ·  MTP+DMTP  ·  VirtualKV  ·  M5 Pro", font=self.f_title, fill=IVORY)
        d.text((48, 72), f"prompt  \"{PROMPT_LABEL}\"", font=self.f_meta, fill=SLATE)
        # Meta line (left)
        ttfa_ms = tr["ttfa_ms"]
        if len(w_toks) > 0 and ttfa_ms >= 0:
            ttfa_txt = f"TTFA {ttfa_ms:.0f} ms"
            ttfa_col = GOLD
        else:
            ttfa_txt = "TTFA —"
            ttfa_col = DIM
        mx = 48.0
        d.text((mx, 108), ttfa_txt, font=self.f_meta_b, fill=ttfa_col)
        mx += d.textlength(ttfa_txt, font=self.f_meta_b)
        sep1 = "   ·   mode "
        d.text((mx, 108), sep1, font=self.f_meta, fill=DIM)
        mx += d.textlength(sep1, font=self.f_meta)
        d.text((mx, 108), mode_lbl, font=self.f_meta_b, fill=mode_col)
        mx += d.textlength(mode_lbl, font=self.f_meta_b)
        sep2 = "   ·   kv_copied "
        d.text((mx, 108), sep2, font=self.f_meta, fill=DIM)
        mx += d.textlength(sep2, font=self.f_meta)
        kv_val = f"{int(done_ev.get('kv_bytes_copied', 0))} B"
        d.text((mx, 108), kv_val, font=self.f_meta_b, fill=SAGE)
        mx += d.textlength(kv_val, font=self.f_meta_b)
        sep3 = "   ·   1:1 real-time"
        d.text((mx, 108), sep3, font=self.f_meta, fill=DIM)

        # Hero metric (right): live combined tok/s
        hero_s = f"{tok_s:4.1f}"
        hw = d.textlength(hero_s, font=self.f_hero)
        uw = d.textlength(" tok/s", font=self.f_hero_u)
        d.text((1872 - hw - uw, 40), hero_s, font=self.f_hero, fill=IVORY)
        d.text((1872 - uw, 66), " tok/s", font=self.f_hero_u, fill=SLATE)
        sub_r = f"{len(t_toks)} T  +  {len(w_toks)} W tokens"
        sw = d.textlength(sub_r, font=self.f_kicker)
        d.text((1872 - sw, 108), sub_r, font=self.f_kicker, fill=DIM)

        # Subtle crimson hairline accent on injection moment (header rule only, no glow)
        if inj_flash > 0.02:
            c_inj = mix(RULE, CRIMSON, inj_flash)
            d.line([(48, 148), (1872, 148)], fill=c_inj, width=2)

        # ── Left column: 01 thinker · internal reasoning ───────────────────────
        d.text((68, 178), "01  thinker · internal reasoning", font=self.f_col_hdr, fill=SLATE)
        th_done = cur_state in ("writer_only", "done")
        t_badge = "done · </think>" if th_done else (f"{len(t_toks)} tok" if t_toks else "prefilling…")
        tbw = d.textlength(t_badge, font=self.f_col_tag)
        d.text((922 - tbw, 179), t_badge, font=self.f_col_tag, fill=SAGE if th_done else DIM)

        t_segs, saw_408 = tag_thinker_segments(tr["thinker_tokens"], t_eff, inj_ev)
        if saw_408 and not th_done:
            d.line([(48, 206), (942, 206)], fill=GOLD, width=1)
        t_lines = build_styled_lines(t_segs, max_cols=82)
        t_cur = None if (th_done or not t_toks) else SLATE
        render_styled_column(
            d, t_lines, 68, 224, 854, 16, 23,
            self.f_body_t, self.f_body_tb, self.tag_cols_t, t_cur, self.char_wt,
        )

        # Quiet editorial mode-check logit log in lower half of Thinker column
        log_y0 = 618
        d.line([(68, log_y0), (922, log_y0)], fill=RULE, width=1)
        d.text((68, log_y0 + 10), "mode_switch · zero-shot yes/no logsumexp", font=self.f_col_tag, fill=DIM)
        last_modes = modes_now[-10:]
        ly = log_y0 + 36
        if not last_modes:
            d.text((68, ly), "waiting for first paragraph / interval check…", font=self.f_log, fill=DIM)
        for m in last_modes:
            yes_s = float(m["yes_score"])
            no_s = float(m["no_score"])
            cw = bool(m["continue_writing"])
            tag_s = "YES" if cw else "NO "
            tag_c = SAGE if cw else GOLD
            d.text((68, ly), f"step {int(m['step']):3d}   {float(m['elapsed_ms'])/1000.0:5.2f}s", font=self.f_log, fill=DIM)
            d.text((238, ly), tag_s, font=self.f_log_b, fill=tag_c)
            d.text((294, ly), f"yes {yes_s:6.3f}   no {no_s:6.3f}   →  {m['state']}", font=self.f_log, fill=SLATE if cw else mix(IVORY, DIM, 0.25))
            ly += 23
        if inj_active and inj_ev:
            d.line([(68, 902), (922, 902)], fill=CRIMSON, width=1)
            d.text((68, 910), f"user_injected @ step {inj_ev['step']} ({float(inj_ev['elapsed_ms'])/1000.0:.2f}s) · {inj_ev['tokens']} tok · kv_bytes_copied = 0 B", font=self.f_log, fill=CRIMSON)

        # ── Right column: 02 writer · live user output ─────────────────────────
        d.text((998, 178), "02  writer · live user output", font=self.f_col_hdr, fill=IVORY)
        w_paused = (not is_done) and len(w_toks) > 0 and cur_state == "thinker_only"
        if is_done:
            w_badge, w_bcol = "complete · \\boxed{408}", GOLD
        elif w_paused:
            w_badge, w_bcol = "paused · waiting for thinker", GOLD
        elif len(w_toks) > 0:
            w_badge, w_bcol = "streaming live", SAGE
        else:
            w_badge, w_bcol = "waiting for mode yes", DIM
        wbw = d.textlength(w_badge, font=self.f_col_tag)
        d.text((1852 - wbw, 179), w_badge, font=self.f_col_tag, fill=w_bcol)
        if w_paused:
            d.line([(978, 206), (1872, 206)], fill=GOLD, width=1)

        w_text = "".join(str(e["text"]) for e in w_toks)
        w_segs = tag_writer_segments(w_text, active_408=("408" in w_text))
        w_lines = build_styled_lines(w_segs, max_cols=82)
        w_cur = None if (is_done or len(w_toks) == 0) else (mix(GOLD, DIM, 0.5) if w_paused else SAGE)
        render_styled_column(
            d, w_lines, 998, 222, 854, 35, 20,
            self.f_body_w, self.f_body_wb, self.tag_cols_w, w_cur, self.char_ww,
        )

        # ── Bottom real-time timeline strip ────────────────────────────────────
        tx0, tx1, ty0, ty1 = 48, 1872, 972, 990
        tw = tx1 - tx0
        d.rectangle([tx0, ty0, tx1, ty1], fill=(18, 22, 26), outline=RULE, width=1)
        pts = tr["state_pts"]
        for i, (ts, st) in enumerate(pts):
            te = pts[i + 1][0] if i + 1 < len(pts) else total_ms
            if ts >= t_eff:
                break
            te_c = min(te, t_eff)
            x_a = tx0 + int(tw * (ts / total_ms))
            x_b = tx0 + int(tw * (te_c / total_ms))
            if x_b <= x_a:
                x_b = x_a + 1
            sc = SLATE if st == "thinker_only" else (SAGE if st == "thinker_and_writer" else W_ONLY_COL)
            d.rectangle([x_a, ty0 + 1, min(x_b, tx1 - 1), ty1 - 1], fill=sc)
        # Mode check gold ticks
        for m in modes_now:
            xm = tx0 + int(tw * (float(m["elapsed_ms"]) / total_ms))
            d.line([(xm, ty0 - 4), (xm, ty1 + 4)], fill=GOLD, width=2)
        # Injection crimson tick
        if inj_active and inj_ev:
            xi = tx0 + int(tw * (float(inj_ev["elapsed_ms"]) / total_ms))
            d.line([(xi, ty0 - 8), (xi, ty1 + 8)], fill=CRIMSON, width=3)
        # Legend + elapsed clock
        lx = 48.0
        for label, col in (("T_ONLY", SLATE), ("DUAL B2", SAGE), ("W_ONLY", W_ONLY_COL), ("MODE_CHK", GOLD), ("INJECT", CRIMSON)):
            d.rectangle([int(lx), 1001, int(lx) + 10, 1009], fill=col)
            lx += 16
            d.text((int(lx), 997), label, font=self.f_time, fill=DIM)
            lx += d.textlength(label, font=self.f_time) + 22
        clk = f"t = {t_eff/1000.0:5.2f}s / {total_ms/1000.0:5.2f}s"
        cw = d.textlength(clk, font=self.f_time)
        d.text((1872 - cw, 997), clk, font=self.f_time, fill=SLATE)

        # ── Footer editorial line ──────────────────────────────────────────────
        if is_done:
            foot = (
                f"TTFA {tr['ttfa_ms']:.0f} ms   ·   total {total_ms/1000.0:.1f}s   ·   "
                f"{float(done_ev.get('tok_s', 0)):.1f} tok/s   ·   "
                f"{int(done_ev.get('mode_checks', 0))} mode checks   ·   "
                f"kv_bytes_copied: {int(done_ev.get('kv_bytes_copied', 0))} B (zero-copy)"
            )
            d.text((48, 1034), foot, font=self.f_meta_b, fill=IVORY)
        else:
            d.text((48, 1034), "bonsai-2.5-27b-v2.bq35 + mtp.bm2  ·  single unrotated KV pool  ·  exact GDN affine + O(1) rollback  ·  0 B copied", font=self.f_meta, fill=DIM)
        return img


def main() -> int:
    ap = argparse.ArgumentParser(description="Render AsyncReasoning Nordic-matte 1080p60 MP4 + GIF")
    ap.add_argument("--trace", default="/tmp/async_demo_trace.jsonl")
    ap.add_argument("--mp4", default="media/bonsai_async_realtime.mp4")
    ap.add_argument("--gif", default="media/bonsai_async_realtime.gif")
    ap.add_argument("--end-hold-s", type=float, default=2.2)
    ap.add_argument("--previews-only", action="store_true")
    args = ap.parse_args()

    trace = load_trace(Path(args.trace))
    renderer = Renderer(trace)
    total_ms = trace["total_ms"]

    # Export 3 real moment preview PNGs
    t_ttfa = max(trace["ttfa_ms"] + 160.0, 1050.0)
    inj_ms = float(trace["injects"][0]["elapsed_ms"]) if trace["injects"] else total_ms * 0.25
    t_inj = inj_ms + 320.0
    t_fin = total_ms + 500.0
    for name, ts in (
        ("/tmp/async_preview_ttfa.png", t_ttfa),
        ("/tmp/async_preview_inject.png", t_inj),
        ("/tmp/async_preview_final.png", t_fin),
    ):
        renderer.render_frame(ts).save(name)
        print(f"Saved preview {name} (t={ts/1000.0:.2f}s)")

    if args.previews_only:
        return 0

    mp4_path = Path(args.mp4)
    gif_path = Path(args.gif)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    dur_s = total_ms / 1000.0 + args.end_hold_s
    n_frames = int(round(dur_s * FPS))
    print(f"Rendering {n_frames} frames ({dur_s:.2f}s @ {FPS}fps, 1:1 real-time compute {total_ms/1000.0:.2f}s) -> {mp4_path}")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    # Cache last frame bytes so end-hold frames encode instantaneously
    last_bytes: bytes | None = None
    for fi in range(n_frames):
        t_ms = (fi / FPS) * 1000.0
        if t_ms >= total_ms and last_bytes is not None:
            proc.stdin.write(last_bytes)
            continue
        frame = renderer.render_frame(t_ms)
        raw = frame.tobytes()
        if t_ms >= total_ms:
            last_bytes = raw
        proc.stdin.write(raw)
        if (fi + 1) % 180 == 0 or fi + 1 == n_frames:
            print(f"  frame {fi + 1}/{n_frames} (t={t_ms/1000.0:.2f}s)", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"ffmpeg mp4 failed (rc={rc}): {err[-500:]}")
    print(f"Wrote MP4 -> {mp4_path} ({mp4_path.stat().st_size / (1024*1024):.2f} MB)")

    # Crisp palettegen GIF preview (960px wide, 12fps)
    gif_cmd = [
        "ffmpeg", "-y", "-i", str(mp4_path),
        "-vf", "fps=12,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        "-loop", "0", str(gif_path),
    ]
    grc = subprocess.run(gif_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if grc.returncode != 0:
        raise RuntimeError(f"ffmpeg gif failed: {grc.stderr.decode('utf-8', errors='replace')[-400:]}")
    print(f"Wrote GIF -> {gif_path} ({gif_path.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
