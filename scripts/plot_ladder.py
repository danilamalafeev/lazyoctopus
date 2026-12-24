#!/usr/bin/env python3
"""Generate the Apple M5 Pro scaling ladder & 27B Stage 10 hero plot.

Primary renderer: Pillow (zero external deps beyond Pillow, matching the repo's
`bench_mlx_stage9.py` chart style). If Pillow is unavailable, falls back to the
legacy matplotlib renderer when matplotlib imports successfully.
"""
from __future__ import annotations

import pathlib

OUT_PATH = pathlib.Path(__file__).resolve().parent.parent / "plots" / "scaling_ladder_m5pro.png"

# Palette (matches bench_mlx_stage9.py / existing matplotlib plots)
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_GRID = "#CBD5E1"
C_BG = "#F8FAFC"
C_BORDER = "#CBD5E1"
C_GPU = "#0F766E"
C_WALL = "#38BDF8"
C_MTP_GPU = "#D97706"
C_MTP_WALL = "#FBBF24"
C_GOOD = "#065F46"
C_BADGE_BG = "#ECFDF5"
C_BADGE_BORDER = "#10B981"
C_AMBER_BG = "#FEF3C7"
C_AMBER_BORDER = "#F59E0B"
C_AMBER_TEXT = "#92400E"

# Final Stage 10 numbers (source: .research/mlx_stage10_summary.md / results.json)
DECODE_LADDER = [
    # (line1, line2, gpu, wall, accelerated)
    ("Falcon-E-1B-Instruct", "(Llama, base243)", 423.6, 422.6, False),
    ("Ternary-Bonsai-1.7B", "(Qwen3, g128)", 401.3, 399.0, False),
    ("BitNet-b1.58-2B-4T", "(ReLU² + SubLN)", 324.2, 323.5, False),
    ("Ternary-Bonsai-4B", "(Qwen3, g128)", 198.5, 198.1, False),
    ("Ternary-Bonsai-2-4B", "(GDN + Attn, had=512)", 151.6, 151.4, False),
    ("Bonsai-8B ← 1.7B SpecDec K=2", "(cross-model, exact parity)", 126.8, 122.8, True),
    ("Ternary-Bonsai-8B", "(Qwen3, untied)", 114.8, 114.7, False),
    ("Bonsai-2.5-27B + Adaptive MTP", "(short prompt)", 57.5, 56.3, True),
    ("Bonsai-2.5-27B Base", "(M=1)", 32.8, 32.7, False),
]

PREFILL_STAGE10 = [
    ("pp512", 512, 671.3, 762.7),
    ("pp2048", 2048, 646.4, 3168.5),
    ("pp4096", 4096, 605.6, 6763.8),
    ("pp8192", 8192, 537.0, 15255.7),
]

DECODE_STAGE10 = [
    # (line1, line2, gpu, wall, accelerated)
    ("Short prompt", "Base", 32.8, 32.7, False),
    ("Short prompt", "Adaptive MTP", 57.5, 56.3, True),
    ("pos2048", "Base", 31.3, 31.2, False),
    ("pos2048", "Adaptive MTP", 59.1, 57.9, True),
]


# ---------------------------------------------------------------------------
# Pillow renderer
# ---------------------------------------------------------------------------

def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = []
    mpl_ttf = pathlib.Path("/opt/anaconda3/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf")
    for base in (mpl_ttf, pathlib.Path("/Users/danilamalafeev/.local/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf")):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates.append(str(base / name))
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
        try:
            width = d.textlength(trial, font=font)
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


def render_pil(out_path: pathlib.Path) -> None:
    from PIL import Image, ImageDraw

    W, H = 3000, 1280
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)

    f_title = _font(42, True)
    f_sub = _font(20, False)
    f_panel = _font(28, True)
    f_panel_sub = _font(17, False)
    f_label = _font(19, True)
    f_label_sub = _font(15, False)
    f_val = _font(18, True)
    f_val_sub = _font(17, False)
    f_axis = _font(17, False)
    f_tick = _font(16, False)
    f_legend = _font(15, False)
    f_badge = _font(18, True)
    f_note = _font(14, False)
    f_foot = _font(13, False)

    def panel(x, y, w, h, title, subtitle=None):
        d.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=C_BG, outline=C_BORDER, width=2)
        d.text((x + 24, y + 18), title, font=f_panel, fill=C_TEXT)
        if subtitle:
            d.text((x + 24, y + 54), subtitle, font=f_panel_sub, fill=C_SUB)

    def legend_item(x, y, color, label, font=None):
        font = font or f_legend
        d.rounded_rectangle([x, y + 2, x + 18, y + 17], radius=4, fill=color)
        d.text((x + 26, y), label, font=font, fill=C_SUB)
        return x + 26 + int(d.textlength(label, font=font)) + 30

    # ---------------- Header ----------------
    d.text((56, 30),
           "Ternary Metal Engine — Apple M5 Pro (20 GPU Cores, 48 GB Unified Memory, 289.3 GB/s Ceiling)",
           font=f_title, fill=C_TEXT)
    d.text((56, 88),
           "Live end-to-end decode (GPU / Wall tok/s)  •  Stage 10 Ternary-Bonsai-2.5-27B prefill & long-context Adaptive MTP  •  exact greedy parity",
           font=f_sub, fill=C_SUB)
    d.line([(56, 138), (W - 56, 138)], fill=C_BORDER, width=2)

    # =====================================================================
    # Panel A: Live End-to-End Decode Ladder (1B -> 27B)
    # =====================================================================
    ax, ay, aw, ah = 56, 160, 1660, 1014
    panel(ax, ay, aw, ah, "A. Live End-to-End Decode Ladder (1B → 27B)")

    lx = ax + 24
    ly = ay + 64
    lx = legend_item(lx, ly, C_GPU, "GPU tok/s")
    lx = legend_item(lx, ly, C_WALL, "Wall-clock tok/s")
    lx = legend_item(lx, ly, C_MTP_GPU, "MTP / SpecDec GPU")
    lx = legend_item(lx, ly, C_MTP_WALL, "MTP / SpecDec Wall")

    max_label_w = max(int(d.textlength(l1, font=f_label)) for l1, _, _, _, _ in DECODE_LADDER)
    left = ax + max(290, 24 + max_label_w + 26)
    right = ax + aw - 96
    top = ay + 112
    bottom = ay + ah - 176
    xmax = 480.0

    def x_of(v):
        return left + (right - left) * (v / xmax)

    # vertical grid + x tick labels
    for tick in range(0, 481, 100):
        gx = x_of(tick)
        _dashed_vline(d, gx, top, bottom, C_GRID, width=1)
        d.text((gx, bottom + 12), f"{tick}", font=f_tick, fill=C_SUB, anchor="ma")
    d.text(((left + right) / 2, bottom + 52),
           "Decode Throughput (tokens / sec, higher is better)",
           font=f_axis, fill="#334155", anchor="ma")

    n = len(DECODE_LADDER)
    row_h = (bottom - top) / n
    bar_h = 24
    for i, (l1, l2, gpu, wall, accel) in enumerate(DECODE_LADDER):
        cy = top + row_h * (i + 0.5)
        g_col = C_MTP_GPU if accel else C_GPU
        w_col = C_MTP_WALL if accel else C_WALL
        # labels (right-aligned against plot left edge)
        d.text((left - 18, cy - 14), l1, font=f_label, fill=C_TEXT, anchor="rm")
        d.text((left - 18, cy + 13), l2, font=f_label_sub, fill=C_SUB, anchor="rm")
        # GPU bar
        g_end = x_of(gpu)
        if g_end - left >= 2:
            d.rounded_rectangle([left, cy - bar_h - 2, g_end, cy - 2], radius=4, fill=g_col)
        d.text((g_end + 10, cy - bar_h / 2 - 2), f"{gpu:.1f}", font=f_val, fill=C_TEXT, anchor="lm")
        # Wall bar
        w_end = x_of(wall)
        if w_end - left >= 2:
            d.rounded_rectangle([left, cy + 1, w_end, cy + 1 + bar_h], radius=4, fill=w_col)
        d.text((w_end + 10, cy + bar_h / 2 + 1), f"{wall:.1f}", font=f_val_sub, fill=C_SUB, anchor="lm")
        # subtle separator between rows
        if i < n - 1:
            sep_y = top + row_h * (i + 1)
            d.line([(left, sep_y), (right, sep_y)], fill="#E2E8F0", width=1)

    # Panel A footnotes
    n1 = ("Cross-model SpecDec: 1.7B draft → 8B target, K=2 = 126.8 GPU / 122.8 Wall tok/s vs 8B base 114.8 / 114.7 "
          "(1.10× / 1.07×), 64/64 exact greedy parity.")
    n2 = ("27B short prompt: Base 32.8 / 32.7, Adaptive MTP 57.5 / 56.3 tok/s GPU / Wall.  "
          "Stage 10 pos2048 Adaptive MTP: 59.1 / 57.9 tok/s.")
    d.text((ax + 24, ay + ah - 76), n1, font=f_note, fill=C_SUB)
    d.text((ax + 24, ay + ah - 48), n2, font=f_note, fill=C_SUB)

    # =====================================================================
    # Panel B: 27B Stage 10 prefill + Adaptive MTP
    # =====================================================================
    bx, by, bw, bh = 1760, 160, 1184, 1014
    panel(bx, by, bw, bh, "B. Ternary-Bonsai-2.5-27B — Stage 10",
          "Chunked prefill (C=512) + OTF W8A8 MPP, and Adaptive MTP K∈{1,2}")

    # Badge: pp512 range
    badge_txt = "Stage 10 pp512 prefill: 671–682 tok/s"
    bw_badge = int(d.textlength(badge_txt, font=f_badge)) + 34
    bx_badge = bx + bw - bw_badge - 24
    by_badge = by + 22
    d.rounded_rectangle([bx_badge, by_badge, bx_badge + bw_badge, by_badge + 42], radius=8,
                        fill=C_BADGE_BG, outline=C_BADGE_BORDER, width=1)
    d.text((bx_badge + bw_badge / 2, by_badge + 21), badge_txt, font=f_badge, fill=C_GOOD, anchor="mm")

    # ---- B1: prefill bars ----
    d.text((bx + 24, by + 96), "Prefill throughput — tokens/sec (max-new 8)", font=f_label, fill=C_TEXT)
    p_left, p_right = bx + 104, bx + bw - 40
    p_top, p_bottom = by + 156, by + 474
    p_ymax = 760.0

    def py_of(v):
        return p_bottom - (p_bottom - p_top) * (v / p_ymax)

    for tick in range(0, 761, 200):
        gy = py_of(tick)
        _dashed_hline(d, p_left, p_right, gy, C_GRID, width=1)
        d.text((p_left - 10, gy), f"{tick}", font=f_tick, fill=C_SUB, anchor="rm")
    d.text((bx + 22, (p_top + p_bottom) / 2), "tok/s", font=f_axis, fill=C_SUB, anchor="lm")

    p_group = (p_right - p_left) / len(PREFILL_STAGE10)
    p_bar_w = 112
    for i, (case, plen, tps, ttft) in enumerate(PREFILL_STAGE10):
        cx = p_left + p_group * (i + 0.5)
        x0 = cx - p_bar_w / 2
        y0 = py_of(tps)
        d.rounded_rectangle([x0, y0, x0 + p_bar_w, p_bottom], radius=6, fill=C_GPU)
        d.text((cx, y0 - 8), f"{tps:.1f}", font=f_val, fill=C_TEXT, anchor="mb")
        d.text((cx, p_bottom + 12), case, font=f_label, fill=C_TEXT, anchor="ma")
        d.text((cx, p_bottom + 36), f"P={plen} · TTFT {ttft:,.1f} ms", font=f_label_sub, fill=C_SUB, anchor="ma")
    d.line([(p_left, p_bottom), (p_right, p_bottom)], fill=C_BORDER, width=2)

    # ---- B2: decode bars ----
    d.text((bx + 24, by + 560), "Decode — GPU / Wall tok/s (Adaptive MTP vs Base)", font=f_label, fill=C_TEXT)
    q_left, q_right = bx + 104, bx + bw - 52
    q_top, q_bottom = by + 636, by + 882
    q_ymax = 72.0

    def qy_of(v):
        return q_bottom - (q_bottom - q_top) * (v / q_ymax)

    for tick in range(0, 73, 20):
        gy = qy_of(tick)
        _dashed_hline(d, q_left, q_right, gy, C_GRID, width=1)
        d.text((q_left - 10, gy), f"{tick}", font=f_tick, fill=C_SUB, anchor="rm")
    d.text((bx + 22, (q_top + q_bottom) / 2), "tok/s", font=f_axis, fill=C_SUB, anchor="lm")

    q_group = (q_right - q_left) / len(DECODE_STAGE10)
    q_bar_w = 62
    q_gap = 8
    for i, (l1, l2, gpu, wall, accel) in enumerate(DECODE_STAGE10):
        cx = q_left + q_group * (i + 0.5)
        g_col = C_MTP_GPU if accel else C_GPU
        w_col = C_MTP_WALL if accel else C_WALL
        x_g = cx - q_bar_w - q_gap / 2
        x_w = cx + q_gap / 2
        yg = qy_of(gpu)
        yw = qy_of(wall)
        d.rounded_rectangle([x_g, yg, x_g + q_bar_w, q_bottom], radius=5, fill=g_col)
        d.rounded_rectangle([x_w, yw, x_w + q_bar_w, q_bottom], radius=5, fill=w_col)
        d.text((x_g + q_bar_w / 2, yg - 6), f"{gpu:.1f}", font=f_val, fill=C_TEXT, anchor="mb")
        d.text((x_w + q_bar_w / 2, yw - 6), f"{wall:.1f}", font=f_val_sub, fill=C_SUB, anchor="mb")
        d.text((cx, q_bottom + 12), l1, font=f_label_sub, fill=C_SUB, anchor="ma")
        d.text((cx, q_bottom + 32), l2, font=f_label, fill=(C_AMBER_TEXT if accel else C_TEXT), anchor="ma")
    d.line([(q_left, q_bottom), (q_right, q_bottom)], fill=C_BORDER, width=2)

    # Decode legend (bottom of panel B)
    lx2 = bx + 104
    ly2 = by + 952
    lx2 = legend_item(lx2, ly2, C_GPU, "Base GPU")
    lx2 = legend_item(lx2, ly2, C_WALL, "Base Wall")
    lx2 = legend_item(lx2, ly2, C_MTP_GPU, "Adaptive MTP GPU")
    lx2 = legend_item(lx2, ly2, C_MTP_WALL, "Adaptive MTP Wall")

    # Callout box for pos2048 Adaptive MTP (right-aligned on the B2 heading row)
    call_txt = "pos2048 Adaptive MTP: 59.1 GPU / 57.9 Wall tok/s (21/21 accept)"
    call_w = int(d.textlength(call_txt, font=f_legend)) + 24
    call_x = bx + bw - call_w - 24
    call_y = by + 560
    d.rounded_rectangle([call_x, call_y, call_x + call_w, call_y + 32], radius=6,
                        fill=C_AMBER_BG, outline=C_AMBER_BORDER, width=1)
    d.text((call_x + call_w / 2, call_y + 16), call_txt, font=f_legend, fill=C_AMBER_TEXT, anchor="mm")

    # =====================================================================
    # Footer
    # =====================================================================
    d.line([(56, 1194), (W - 56, 1194)], fill=C_BORDER, width=1)
    foot_l = "Source: .research/mlx_stage10_summary.md + repo benchmark records  •  Stage 10 pp512 range 671–682 tok/s (summary 671.30)"
    foot_r = "Generated by scripts/plot_ladder.py  •  GPU = GPUStartTime/GPUEndTime; Wall = end-to-end"
    d.text((56, 1208), foot_l, font=f_foot, fill=C_SUB)
    d.text((W - 56, 1208), foot_r, font=f_foot, fill=C_SUB, anchor="ra")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {W}x{H})")


# ---------------------------------------------------------------------------
# Legacy matplotlib fallback (only used if Pillow is unavailable)
# ---------------------------------------------------------------------------

def render_matplotlib(out_path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    rows = list(reversed(DECODE_LADDER))
    labels = [f"{a}\n{b}" for a, b, _, _, _ in rows]
    gpu = np.array([r[2] for r in rows])
    wall = np.array([r[3] for r in rows])
    accel = [r[4] for r in rows]
    y = np.arange(len(rows))
    h = 0.36
    ax1.barh(y + h / 2, gpu, height=h, color=["#D97706" if a else "#0F766E" for a in accel], label="GPU tok/s", zorder=3)
    ax1.barh(y - h / 2, wall, height=h, color=["#FBBF24" if a else "#38BDF8" for a in accel], label="Wall-clock tok/s", zorder=3)
    for i, (g, w) in enumerate(zip(gpu, wall)):
        ax1.text(g + 6, y[i] + h / 2, f"{g:.1f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0F172A")
        ax1.text(w + 6, y[i] - h / 2, f"{w:.1f}", va="center", ha="left", fontsize=7.8, color="#475569")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.2, color="#1E293B")
    ax1.set_xlabel("Decode Throughput (tokens / sec, higher is better)", fontsize=9.6, color="#334155")
    ax1.set_title("A. Live End-to-End Decode Ladder (1B → 27B)", pad=12, color="#0F172A")
    ax1.set_xlim(0, 495)
    ax1.grid(axis="x", linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)

    cats = [r[0] for r in PREFILL_STAGE10]
    x = np.arange(len(cats))
    ax2.bar(x, [r[2] for r in PREFILL_STAGE10], width=0.56, color="#0F766E", zorder=3)
    for xi, r in zip(x, PREFILL_STAGE10):
        ax2.text(xi, r[2] + 12, f"{r[2]:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.2, color="#1E293B")
    ax2.set_ylabel("Prefill tokens / sec", fontsize=9.4, color="#334155")
    ax2.set_title("B. 27B Stage 10 Prefill (pp512 671–682 tok/s)", pad=12, color="#0F172A")
    ax2.set_ylim(0, 790)
    ax2.grid(axis="y", linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(0.5, 0.88, "pos2048 Adaptive MTP: 59.1 GPU / 57.9 Wall tok/s",
             transform=ax2.transAxes, ha="center", fontsize=8.4, fontweight="bold", color="#92400E",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor="#F59E0B", linewidth=0.8))

    fig.suptitle("Ternary Metal Engine — Apple M5 Pro (20 GPU Cores, 48 GB Unified Memory, 289.3 GB/s Ceiling)",
                 fontsize=13.2, fontweight="bold", color="#0F172A", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    try:
        import PIL  # noqa: F401
        render_pil(OUT_PATH)
    except Exception as pil_exc:
        try:
            render_matplotlib(OUT_PATH)
        except Exception as mpl_exc:
            raise SystemExit(
                f"Failed to render {OUT_PATH}: PIL error: {pil_exc}; matplotlib fallback error: {mpl_exc}"
            )


if __name__ == "__main__":
    main()
