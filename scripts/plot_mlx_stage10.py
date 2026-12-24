#!/usr/bin/env python3
"""Render publication-ready Apple M5 Pro Stage 10 chart: Ours vs Official Apple MLX.

Reads `.research/mlx_stage10_results.json` when present (all 10 Stage 10 cases:
pp512/pp2048/pp4096/pp8192 prefill + pos2048/pos4096/pos8192 Base & Adaptive MTP,
plus memory/load metrics), with a built-in verified fallback matching
`.research/mlx_stage10_summary.md`. Zero deps beyond Pillow (PIL).
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / ".research" / "mlx_stage10_results.json"
OUT_PATH = ROOT / "plots" / "mlx_stage10_m5pro.png"

# Palette
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_GRID = "#CBD5E1"
C_BG = "#F8FAFC"
C_BORDER = "#CBD5E1"
C_OURS_GPU = "#0F766E"
C_OURS_WALL = "#38BDF8"
C_MLX_BASE = "#64748B"
C_MLX_MTP = "#F59E0B"
C_GOOD = "#065F46"
C_BADGE_BG = "#ECFDF5"
C_BADGE_BORDER = "#10B981"
C_AMBER_BG = "#FFFBEB"
C_AMBER_BORDER = "#F59E0B"
C_AMBER_TEXT = "#92400E"

# Verified fallback numbers from .research/mlx_stage10_summary.md
FALLBACK_SUMMARY = {
    "prefill": [
        {"case": "pp512", "prompt_len": 512, "ours_prefill_tok_s": 671.30, "mlx_prefill_tok_s": 435.51,
         "ratio": 1.5414, "ours_ttft_ms": 762.7, "mlx_ttft_ms": 1175.6},
        {"case": "pp2048", "prompt_len": 2048, "ours_prefill_tok_s": 646.37, "mlx_prefill_tok_s": 441.88,
         "ratio": 1.4628, "ours_ttft_ms": 3168.5, "mlx_ttft_ms": 4634.7},
        {"case": "pp4096", "prompt_len": 4096, "ours_prefill_tok_s": 605.58, "mlx_prefill_tok_s": 432.05,
         "ratio": 1.4016, "ours_ttft_ms": 6763.8, "mlx_ttft_ms": 9480.3},
        {"case": "pp8192", "prompt_len": 8192, "ours_prefill_tok_s": 536.98, "mlx_prefill_tok_s": 415.66,
         "ratio": 1.2919, "ours_ttft_ms": 15255.7, "mlx_ttft_ms": 19708.3},
    ],
    "decode": [
        {"case": "pos2048", "group": "base", "ours_gpu_tok_s": 31.30, "ours_wall_tok_s": 31.20,
         "mlx_tok_s": 28.91, "mlx_block_size": None, "ratio_gpu": 1.0828, "ratio_wall": 1.0793},
        {"case": "pos2048", "group": "mtp", "ours_gpu_tok_s": 59.10, "ours_wall_tok_s": 57.90,
         "mlx_tok_s": 40.65, "mlx_block_size": 3, "ratio_gpu": 1.4539, "ratio_wall": 1.4244},
        {"case": "pos4096", "group": "base", "ours_gpu_tok_s": 30.40, "ours_wall_tok_s": 30.30,
         "mlx_tok_s": 28.37, "mlx_block_size": None, "ratio_gpu": 1.0717, "ratio_wall": 1.0682},
        {"case": "pos4096", "group": "mtp", "ours_gpu_tok_s": 54.40, "ours_wall_tok_s": 53.40,
         "mlx_tok_s": 35.94, "mlx_block_size": 3, "ratio_gpu": 1.5136, "ratio_wall": 1.4858},
        {"case": "pos8192", "group": "base", "ours_gpu_tok_s": 28.60, "ours_wall_tok_s": 28.60,
         "mlx_tok_s": 27.15, "mlx_block_size": None, "ratio_gpu": 1.0533, "ratio_wall": 1.0533},
        {"case": "pos8192", "group": "mtp", "ours_gpu_tok_s": 50.10, "ours_wall_tok_s": 49.20,
         "mlx_tok_s": 26.36, "mlx_block_size": 3, "ratio_gpu": 1.9009, "ratio_wall": 1.8668},
    ],
    "load_memory": {
        "ours_load_base_s": 1.400,
        "ours_load_mtp_s": 1.460,
        "mlx_load_base_s": 0.4961,
        "mlx_load_mtp_s": 0.6204,
        "ours_max_rss_bytes": 8324726784,
        "mlx_max_rss_bytes": 9721184256,
        "mlx_peak_memory_bytes": 23547161364,
        "mlx_active_memory_bytes": 8838638356,
        "mlx_processor_build_s": 0.4408,
    },
    "status": {
        "ours": {"total": 10, "ok": 10, "error": 0, "unavailable": 0},
        "mlx": {"total": 13, "ok": 13, "error": 0, "unavailable": 0},
    },
    "parity": [],
}
FALLBACK_META = {
    "tag": "stage10",
    "generated_at": "2026-12-24T17:15:30+03:00",
    "mlx": {"selected": {"mlx_vlm_version": "0.7.4", "mlx_version": "0.32.3", "python_version": "3.12.7"}},
}


def load_data():
    if DATA_JSON.exists():
        try:
            raw = json.loads(DATA_JSON.read_text(encoding="utf-8"))
            summary = raw.get("summary") or {}
            meta = raw.get("meta") or FALLBACK_META
            if len(summary.get("prefill", [])) >= 4 and len(summary.get("decode", [])) >= 6:
                return summary, meta
        except Exception as exc:
            print(f"Warning: could not read {DATA_JSON} ({exc}); using built-in fallback numbers")
    return FALLBACK_SUMMARY, FALLBACK_META


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    mpl_ttf = pathlib.Path("/opt/anaconda3/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf")
    candidates = []
    for base in (mpl_ttf, pathlib.Path.home() / "Library/Python/3.12/lib/python/site-packages/matplotlib/mpl-data/fonts/ttf"):
        candidates.append(str(base / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")))
    if bold:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
        ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _dashed_hline(d, x0, x1, y, color, width=1, dash=10, gap=8):
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + dash, x1), y)], fill=color, width=width)
        x += dash + gap


def _dashed_vline(d, x, y0, y1, color, width=1, dash=10, gap=8):
    y = y0
    while y < y1:
        d.line([(x, y), (x, min(y + dash, y1))], fill=color, width=width)
        y += dash + gap


def _wrap(d, text, font, max_width):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        width = d.textlength(trial, font=font)
        if width <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _fmt(v, nd=2, none="N/A"):
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return none


def _gb(v):
    if isinstance(v, (int, float)):
        return v / 1e9
    return None


def _legend_item(d, x, y, color, label, font):
    d.rounded_rectangle([x, y + 2, x + 18, y + 17], radius=4, fill=color)
    d.text((x + 26, y), label, font=font, fill=C_SUB)
    return x + 26 + int(d.textlength(label, font=font)) + 30


def render(out_path: pathlib.Path, summary: dict, meta: dict) -> None:
    from PIL import Image, ImageDraw

    W, H = 3000, 1776
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)

    f_title = _font(42, True)
    f_sub = _font(19, False)
    f_env = _font(16, False)
    f_panel = _font(27, True)
    f_sec = _font(18, True)
    f_label = _font(17, True)
    f_label_s = _font(14, False)
    f_val = _font(17, True)
    f_val_s = _font(14, False)
    f_axis = _font(16, False)
    f_tick = _font(15, False)
    f_leg = _font(15, False)
    f_ratio = _font(14, True)
    f_ratio_s = _font(13, True)
    f_bullet = _font(15, False)
    f_small = _font(14, False)
    f_foot = _font(16, False)
    f_foot_h = _font(16, True)

    sel = (meta.get("mlx") or {}).get("selected") or {}
    mlx_vlm_v = sel.get("mlx_vlm_version") or "0.7.4"
    mlx_v = sel.get("mlx_version") or "0.32.3"
    py_v = sel.get("python_version") or "3.12.7"
    tag = meta.get("tag") or "stage10"

    # ---------------- Header ----------------
    d.text((56, 28),
           "Ternary-Bonsai-2.5-27B on Apple M5 Pro — Ours vs Official Apple MLX (Stage 10 long-context)",
           font=f_title, fill=C_TEXT)
    d.text((56, 86),
           "Same deterministic prompt ids (bench_daemon formula)  •  greedy temp=0  •  Stage 10 ours: chunked prefill C=512 + OTF W8A8 MPP  •  MLX runtime unchanged",
           font=f_sub, fill=C_SUB)
    d.text((56, 114),
           f"Ours: bonsai2_llm (research/integration, Stage 10)   |   MLX: mlx-vlm {mlx_vlm_v} + PrismML bundled runtime (mlx {mlx_v}, python {py_v})   |   tag: {tag}",
           font=f_env, fill=C_SUB)
    d.line([(56, 146), (W - 56, 146)], fill=C_BORDER, width=2)

    def panel(x, y, w, h, title):
        d.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=C_BG, outline=C_BORDER, width=2)
        d.text((x + 24, y + 16), title, font=f_panel, fill=C_TEXT)

    # =====================================================================
    # Panel A: Prefill throughput
    # =====================================================================
    ax, ay, aw, ah = 56, 162, 1390, 700
    panel(ax, ay, aw, ah, "A. Prefill throughput (pp512–pp8192) — tokens/sec")

    # Legend top-right
    leg_items = [(C_OURS_GPU, "Ours prefill"), (C_MLX_BASE, "MLX prefill")]
    lw = sum(26 + int(d.textlength(lbl, font=f_leg)) + 30 for _, lbl in leg_items)
    lx = ax + aw - lw - 18
    for col, lbl in leg_items:
        lx = _legend_item(d, lx, ay + 24, col, lbl, f_leg)

    prefill = summary.get("prefill", [])[:4]
    p_left, p_right = ax + 100, ax + aw - 34
    p_top, p_bottom = ay + 142, ay + 546
    p_ymax = 780.0

    def py_of(v):
        return p_bottom - (p_bottom - p_top) * (min(max(v, 0.0), p_ymax) / p_ymax)

    for tick in range(0, 701, 100):
        gy = py_of(tick)
        _dashed_hline(d, p_left, p_right, gy, C_GRID, width=1)
        d.text((p_left - 10, gy), f"{tick}", font=f_tick, fill=C_SUB, anchor="rm")
    d.text((ax + 14, (p_top + p_bottom) / 2), "tok/s", font=f_axis, fill=C_SUB, anchor="lm")

    p_group = (p_right - p_left) / max(1, len(prefill))
    p_bar_w = 68
    p_gap = 16
    for i, p in enumerate(prefill):
        cx = p_left + p_group * (i + 0.5)
        ours = p.get("ours_prefill_tok_s")
        mlx = p.get("mlx_prefill_tok_s")
        series = [
            (ours, C_OURS_GPU),
            (mlx, C_MLX_BASE),
        ]
        x0 = cx - (p_bar_w * 2 + p_gap) / 2
        for j, (v, col) in enumerate(series):
            x = x0 + j * (p_bar_w + p_gap)
            if isinstance(v, (int, float)) and v > 0:
                y0 = py_of(v)
                d.rounded_rectangle([x, y0, x + p_bar_w, p_bottom], radius=5, fill=col)
                d.text((x + p_bar_w / 2, y0 - 7), f"{v:.2f}", font=f_val, fill=C_TEXT, anchor="mb")
            else:
                d.text((x + p_bar_w / 2, p_bottom - 8), "N/A", font=f_val_s, fill=C_SUB, anchor="mb")
        r = p.get("ratio")
        if isinstance(r, (int, float)):
            d.rounded_rectangle([cx - 48, ay + 92, cx + 48, ay + 120], radius=6,
                                fill=C_BADGE_BG, outline=C_BADGE_BORDER, width=1)
            d.text((cx, ay + 106), f"{r:.3f}×", font=f_ratio, fill=C_GOOD, anchor="mm")
        d.text((cx, p_bottom + 10), p.get("case", "?"), font=f_label, fill=C_TEXT, anchor="ma")
        ot = p.get("ours_ttft_ms")
        mt = p.get("mlx_ttft_ms")
        if isinstance(ot, (int, float)) and isinstance(mt, (int, float)):
            sub = f"P={p.get('prompt_len')} · TTFT {ot/1000:.2f}/{mt/1000:.2f} s"
        else:
            sub = f"P={p.get('prompt_len')}"
        d.text((cx, p_bottom + 34), sub, font=f_label_s, fill=C_SUB, anchor="ma")
    d.line([(p_left, p_bottom), (p_right, p_bottom)], fill=C_BORDER, width=2)

    d.text((ax + 24, ay + ah - 58),
           "Bars: ours vs MLX prefill tok/s; ratio badge = Ours / MLX.  TTFT shown as ours / MLX seconds (ours GPU CB time; MLX synced wall incl. first token).",
           font=f_small, fill=C_SUB)

    # =====================================================================
    # Panel B: Long-context decode
    # =====================================================================
    bx, by, bw, bh = 1486, 162, 1458, 700
    panel(bx, by, bw, bh, "B. Long-context decode — tokens/sec (GPU / Wall vs MLX)")

    leg_items = [(C_OURS_GPU, "Ours GPU"), (C_OURS_WALL, "Ours Wall"),
                 (C_MLX_BASE, "MLX Base"), (C_MLX_MTP, "MLX MTP (best K)")]
    lx = bx + 24
    for col, lbl in leg_items:
        lx = _legend_item(d, lx, by + 58, col, lbl, f_leg)

    dec = summary.get("decode", [])[:6]
    d_left, d_right = bx + 100, bx + bw - 34
    d_top, d_bottom = by + 176, by + 548
    d_ymax = 70.0

    def dy_of(v):
        return d_bottom - (d_bottom - d_top) * (min(max(v, 0.0), d_ymax) / d_ymax)

    for tick in range(0, 71, 10):
        gy = dy_of(tick)
        _dashed_hline(d, d_left, d_right, gy, C_GRID, width=1)
        d.text((d_left - 10, gy), f"{tick}", font=f_tick, fill=C_SUB, anchor="rm")
    d.text((bx + 14, (d_top + d_bottom) / 2), "tok/s", font=f_axis, fill=C_SUB, anchor="lm")

    d_group = (d_right - d_left) / max(1, len(dec))
    d_bar_w = 42
    d_gap = 8
    prev_case = None
    for i, e in enumerate(dec):
        cx = d_left + d_group * (i + 0.5)
        is_mtp = e.get("group") == "mtp"
        mlx_col = C_MLX_MTP if is_mtp else C_MLX_BASE
        series = [
            (e.get("ours_gpu_tok_s"), C_OURS_GPU, f_val, C_TEXT),
            (e.get("ours_wall_tok_s"), C_OURS_WALL, _font(13, False), C_SUB),
            (e.get("mlx_tok_s"), mlx_col, f_val, C_TEXT),
        ]
        x0 = cx - (d_bar_w * 3 + d_gap * 2) / 2
        for j, (v, col, vf, vc) in enumerate(series):
            x = x0 + j * (d_bar_w + d_gap)
            if isinstance(v, (int, float)) and v > 0:
                y0 = dy_of(v)
                d.rounded_rectangle([x, y0, x + d_bar_w, d_bottom], radius=4, fill=col)
                d.text((x + d_bar_w / 2, y0 - 6), f"{v:.2f}", font=vf, fill=vc, anchor="mb")
            else:
                d.text((x + d_bar_w / 2, d_bottom - 8), "N/A", font=f_small, fill=C_SUB, anchor="mb")
        rg = e.get("ratio_gpu")
        rw = e.get("ratio_wall")
        if isinstance(rg, (int, float)) and isinstance(rw, (int, float)):
            d.text((cx, by + 108), f"GPU {rg:.3f}×", font=f_ratio_s, fill=C_GOOD, anchor="ma")
            d.text((cx, by + 129), f"Wall {rw:.3f}×", font=f_ratio_s, fill=C_GOOD, anchor="ma")
        case = e.get("case", "?")
        d.text((cx, d_bottom + 10), case, font=f_label, fill=C_TEXT, anchor="ma")
        if is_mtp:
            bs = e.get("mlx_block_size")
            mode = f"Adaptive MTP · MLX bs{int(bs)} (K=2)" if bs is not None else "Adaptive MTP"
            mode_col = C_AMBER_TEXT
        else:
            mode = "Base · MLX base"
            mode_col = C_SUB
        d.text((cx, d_bottom + 34), mode, font=f_label_s, fill=mode_col, anchor="ma")
        if prev_case is not None and case != prev_case and i % 2 == 0:
            d.line([(d_left + d_group * i, d_top - 6), (d_left + d_group * i, d_bottom + 56)],
                   fill="#E2E8F0", width=1)
        prev_case = case
    d.line([(d_left, d_bottom), (d_right, d_bottom)], fill=C_BORDER, width=2)

    d.text((bx + 24, by + bh - 58),
           "Ours: GPU / Wall tok/s; MLX has no separate GPU timer (wall only). MLX MTP uses bundled v2 head bs2 (K=1) / bs3 (K=2); best block bs3 plotted.",
           font=f_small, fill=C_SUB)

    # =====================================================================
    # Panel C: Memory footprint & load time
    # =====================================================================
    cx, cy, cw, ch = 56, 886, 1390, 650
    panel(cx, cy, cw, ch, "C. Memory footprint & load time")

    lm = summary.get("load_memory", {}) or {}
    o_rss = _gb(lm.get("ours_max_rss_bytes"))
    m_rss = _gb(lm.get("mlx_max_rss_bytes"))
    m_peak = _gb(lm.get("mlx_peak_memory_bytes"))
    m_active = _gb(lm.get("mlx_active_memory_bytes"))

    d.text((cx + 28, cy + 68), "Memory footprint — GB", font=f_sec, fill=C_TEXT)
    mem_rows = [
        ("Ours max RSS", o_rss, C_OURS_GPU),
        ("MLX max RSS", m_rss, C_MLX_BASE),
        ("MLX active memory", m_active, "#94A3B8"),
        ("MLX allocator peak", m_peak, C_MLX_MTP),
    ]
    m_left, m_right = cx + 310, cx + cw - 150
    m_top, m_bottom = cy + 104, cy + 304
    m_xmax = 26.0

    def mx_of(v):
        return m_left + (m_right - m_left) * (min(max(v, 0.0), m_xmax) / m_xmax)

    for tick in range(0, 26, 5):
        gx = mx_of(tick)
        _dashed_vline(d, gx, m_top, m_bottom, C_GRID, width=1)
        d.text((gx, m_top - 4), f"{tick}", font=f_tick, fill=C_SUB, anchor="mb")
    row_h = (m_bottom - m_top) / len(mem_rows)
    bar_h = 32
    for i, (label, val, col) in enumerate(mem_rows):
        cy0 = m_top + row_h * (i + 0.5)
        d.text((m_left - 14, cy0), label, font=f_label, fill=C_TEXT, anchor="rm")
        if isinstance(val, (int, float)) and val > 0:
            xe = mx_of(val)
            d.rounded_rectangle([m_left, cy0 - bar_h / 2, xe, cy0 + bar_h / 2], radius=5, fill=col)
            d.text((xe + 12, cy0), f"{val:.3f} GB", font=f_val, fill=C_TEXT, anchor="lm")
        else:
            d.text((m_left + 12, cy0), "N/A", font=f_val_s, fill=C_SUB, anchor="lm")

    d.text((cx + 28, cy + 326),
           "Max RSS: /usr/bin/time -l for both processes. MLX allocator peak / active memory: mx.get_peak_memory() / mx.get_active_memory().",
           font=f_small, fill=C_SUB)
    d.text((cx + 28, cy + 348),
           "MLX allocator peak reflects full-sequence prefill lm_head over 8192 positions (see footnote).",
           font=f_small, fill=C_SUB)

    # Load time table
    d.text((cx + 28, cy + 392), "Load time — seconds", font=f_sec, fill=C_TEXT)
    t_left = cx + 42
    t_right = cx + cw - 42
    col_ours = cx + 760
    col_mlx = cx + 1060
    ty = cy + 430
    d.text((col_ours, ty), "Ours", font=f_label, fill=C_TEXT, anchor="ma")
    d.text((col_mlx, ty), "MLX", font=f_label, fill=C_TEXT, anchor="ma")
    d.line([(t_left, ty + 26), (t_right, ty + 26)], fill=C_BORDER, width=1)
    load_rows = [
        ("Weights load (base)", _fmt(lm.get("ours_load_base_s"), 3), _fmt(lm.get("mlx_load_base_s"), 3)),
        ("Weights load + MTP head", _fmt(lm.get("ours_load_mtp_s"), 3), _fmt(lm.get("mlx_load_mtp_s"), 3)),
        ("Processor build (tokenizer)", "—", _fmt(lm.get("mlx_processor_build_s"), 3)),
    ]
    ry = ty + 36
    for label, ours, mlx in load_rows:
        d.text((t_left, ry + 10), label, font=f_label, fill=C_SUB)
        d.text((col_ours, ry + 10), ours, font=f_val, fill=C_TEXT, anchor="ma")
        d.text((col_mlx, ry + 10), mlx, font=f_val, fill=C_TEXT, anchor="ma")
        d.line([(t_left, ry + 40), (t_right, ry + 40)], fill="#E2E8F0", width=1)
        ry += 44
    d.text((cx + 28, cy + ch - 42),
           "Ours load = binary 'Loaded ... in X s' (weights + optional MTP head); MLX = load_vl_model(load_processor=False) + optional load_mtp_head.",
           font=f_small, fill=C_SUB)

    # =====================================================================
    # Panel D: Parity, environment & methodology
    # =====================================================================
    dx, dy, dw, dh = 1486, 886, 1458, 650
    panel(dx, dy, dw, dh, "D. Parity, environment & methodology")

    st = summary.get("status", {})
    o_st = st.get("ours", {})
    m_st = st.get("mlx", {})
    badge = (f"Parity: {o_st.get('ok', 0)}/{o_st.get('total', 0)} ours · "
             f"{m_st.get('ok', 0)}/{m_st.get('total', 0)} MLX rows ok — EXACT greedy match")
    bw_badge = int(d.textlength(badge, font=f_ratio)) + 28
    bx_b = dx + dw - bw_badge - 24
    d.rounded_rectangle([bx_b, dy + 20, bx_b + bw_badge, dy + 52], radius=7,
                        fill=C_BADGE_BG, outline=C_BADGE_BORDER, width=1)
    d.text((bx_b + bw_badge / 2, dy + 36), badge, font=f_ratio, fill=C_GOOD, anchor="mm")

    bullets = [
        "Exact greedy token parity: prefill 8/8 tokens on pp512/pp2048/pp4096/pp8192; decode 32/32 on pos2048/4096/8192 Base & Adaptive MTP; ours Base vs Adaptive MTP 32/32.",
        "Ours Stage 10: chunked prefill C=512 (M>512, M%256==0) + OTF ternary→int8 W8A8 MPP prefill; MTP prefill tail-only; Adaptive MTP k∈{1,2}, thr=2.0 (accept 100.0% / 95.2% / 90.9% at 2K/4K/8K).",
        "Ours computes last-token lm_head only; TTFT = GPU command-buffer time (prefill + lm_head/argmax); decode GPU = GPUStartTime/GPUEndTime, Wall = end-to-end.",
        f"MLX runtime: mlx-vlm {mlx_vlm_v} + PrismML bundled runtime (mlx {mlx_v}, python {py_v}, numpy 2.2.6); single-pass prefill; MLX TTFT = synced wall incl. input prep + first token (no separate GPU timer).",
        "MLX MTP: bundled PrismML v2 head, draft_block_size 2 (K=1) / 3 (K=2); best block bs3 (K=2) wins every 2K/4K/8K case and is plotted. Ours adaptive K∈{1,2}.",
        "MLX warmup: one untimed stream_generate per worker (min(128,P) tokens, max_new≥4, same mode/block path) absorbs Metal/JIT compile; ours compiles shaders during model load before TTFT.",
        "EOS stopping disabled with a never-stop callable so both emit exactly max_new tokens (HF generation_config eos includes 248046, prompt's first generated token; ours header eos=248044).",
        "Prompt ids fed directly to both engines: ((i*1103515245+12345)%50000)+100 (bench_daemon deterministic formula); greedy temp=0.",
        "Stage 10 adds pp8192 (P=8192, max_new 8, max_seq 12288) and pos8192 Base/MTP (max_new 32, max_seq 12288). MLX 8K fits: allocator peak 23.547 GB.",
        "MLX env: system python + pure-python mlx_lm overlay from uv tool env + scipy/sklearn import shim only when scipy fails under numpy2 ABI; no packages modified.",
    ]
    by_text = dy + 74
    max_w = dw - 56
    for b in bullets:
        lines = _wrap(d, "•  " + b, f_bullet, max_w)
        for k, ln in enumerate(lines):
            if by_text > dy + dh - 24:
                break
            d.text((dx + 26, by_text), ln, font=f_bullet, fill=C_TEXT)
            by_text += 22
        by_text += 4

    # =====================================================================
    # Footnote strip (caveat + methodology)
    # =====================================================================
    fx, fy, fw, fh = 56, 1552, W - 112, 138
    d.rounded_rectangle([fx, fy, fx + fw, fy + fh], radius=10, fill=C_AMBER_BG, outline=C_AMBER_BORDER, width=2)
    d.text((fx + 22, fy + 14), "Prefill caveat & methodology:", font=f_foot_h, fill=C_AMBER_TEXT)
    foot = (
        "mlx_vlm 0.7.4 applies lm_head over the full prefill hidden sequence instead of slicing to the last token "
        "(Qwen3_5 LanguageModel does not honor logits_to_keep); our engine computes last-token lm_head only. "
        "MLX is measured as-is — this inflates MLX prefill TTFT and allocator peak (23.547 GB peak vs 8.839 GB active).  "
        "Methodology: identical deterministic prompt ids ((i*1103515245+12345)%50000)+100 fed directly as token ids to both engines; "
        "greedy temp=0; EOS stopping disabled (never-stop) so both emit exactly max_new tokens; untimed warmup per MLX worker; "
        "ours Stage 10 single binary build.  Exact greedy token parity on all prefill (8/8) and decode (32/32) cases; "
        "10/10 ours rows and 13/13 MLX rows ok."
    )
    lines = _wrap(d, foot, f_foot, fw - 44)
    y = fy + 44
    for ln in lines[:4]:
        d.text((fx + 22, y), ln, font=f_foot, fill=C_TEXT)
        y += 24

    # ---------------- Footer ----------------
    d.line([(56, 1712), (W - 56, 1712)], fill=C_BORDER, width=1)
    gen = meta.get("generated_at", "")
    d.text((56, 1724),
           f"Source: .research/mlx_stage10_results.json / mlx_stage10_summary.md  •  generated {gen}  •  Ours vs Official Apple MLX, Apple M5 Pro (20 GPU cores, 48 GB Unified Memory, 289.3 GB/s ceiling)",
           font=f_small, fill=C_SUB)
    d.text((W - 56, 1724),
           "Generated by scripts/plot_mlx_stage10.py  •  GPU = GPUStartTime/GPUEndTime; Wall = end-to-end",
           font=f_small, fill=C_SUB, anchor="ra")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {W}x{H})")


def main() -> None:
    summary, meta = load_data()
    render(OUT_PATH, summary, meta)


if __name__ == "__main__":
    main()
