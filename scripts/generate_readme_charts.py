#!/usr/bin/env python3
"""Generate publication-grade light/dark README charts from benchmark JSON.

Usage:
    uv run --offline --with matplotlib python3 scripts/generate_readme_charts.py
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / ".research" / "FINAL_BENCH_VS_MLX.json"
OUT_DIR = REPO_ROOT / "docs" / "assets"

DPI = 250
FONT_FAMILY = "DejaVu Sans"
SUBTITLE_BASE = (
    "Apple M5 Pro 48 GB \u00b7 Ternary-Bonsai-2.5-27B \u00b7 "
    "interleaved runs with cooldown"
)


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    panel: str
    text: str
    muted: str
    grid: str
    spine: str
    badge_bg: str
    mlx: str
    v2: str
    v1: str
    ref_amber: str
    callout_bg: str
    callout_border: str
    hatch_edge: str
    pareto: str


THEMES: dict[str, Theme] = {
    "light": Theme(
        name="light",
        bg="#FFFFFF",
        panel="#FFFFFF",
        text="#1F2328",
        muted="#57606A",
        grid="#E6EAEF",
        spine="#D0D7DE",
        badge_bg="#F6F8FA",
        mlx="#6E7781",
        v2="#0969DA",
        v1="#0D9488",
        ref_amber="#D97706",
        callout_bg="#F0F6FF",
        callout_border="#0969DA",
        hatch_edge="#FFFFFF",
        pareto="#0969DA",
    ),
    "dark": Theme(
        name="dark",
        bg="#0D1117",
        panel="#0D1117",
        text="#E6EDF3",
        muted="#8B949E",
        grid="#21262D",
        spine="#30363D",
        badge_bg="#161B22",
        mlx="#8B949E",
        v2="#58A6FF",
        v1="#2DD4BF",
        ref_amber="#F59E0B",
        callout_bg="#112233",
        callout_border="#58A6FF",
        hatch_edge="#0D1117",
        pareto="#58A6FF",
    ),
}


def load_summary(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Aggregate benchmark ab rows into median wall/gpu tok/s and max RSS GiB."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    buckets: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(
        lambda: {"wall": [], "gpu": [], "rss": []}
    )
    for row in raw.get("ab", []):
        if row.get("status", "ok") != "ok":
            continue
        cfg = str(row["config"])
        pos = int(row["P"])
        stats = row.get("stats") if isinstance(row.get("stats"), dict) else {}
        wall = row.get("decode_wall_tok_s")
        if wall is None:
            wall = stats.get("decode_wall_tok_s")
        gpu = row.get("decode_gpu_tok_s")
        if gpu is None:
            gpu = stats.get("decode_tok_s")
        rss = row.get("max_rss_bytes")
        b = buckets[(cfg, pos)]
        if wall is not None:
            b["wall"].append(float(wall))
        if gpu is not None:
            b["gpu"].append(float(gpu))
        if rss is not None:
            b["rss"].append(float(rss) / (1024.0**3))

    out: dict[tuple[str, int], dict[str, Any]] = {}
    for key, vals in buckets.items():
        out[key] = {
            "wall": statistics.median(vals["wall"]) if vals["wall"] else None,
            "gpu": statistics.median(vals["gpu"]) if vals["gpu"] else None,
            "rss_max": max(vals["rss"]) if vals["rss"] else None,
            "n": len(vals["wall"]),
        }
    return out


def setup_rc(theme: Theme) -> None:
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "axes.facecolor": theme.panel,
            "figure.facecolor": theme.bg,
            "text.color": theme.text,
            "axes.labelcolor": theme.text,
            "xtick.color": theme.muted,
            "ytick.color": theme.muted,
            "savefig.facecolor": theme.bg,
            "savefig.edgecolor": theme.bg,
        }
    )


def style_axes(ax: plt.Axes, theme: Theme, axis_grid: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme.spine)
    ax.spines["bottom"].set_color(theme.spine)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(
        True,
        axis=axis_grid,
        color=theme.grid,
        linewidth=0.7,
        alpha=0.9,
    )
    ax.tick_params(axis="both", which="both", length=3.5, color=theme.spine)


def add_title_and_subtitle(
    fig: plt.Figure,
    theme: Theme,
    title: str,
    subtitle: str,
    y_title: float = 0.955,
    y_sub: float = 0.903,
) -> None:
    fig.text(
        0.07,
        y_title,
        title,
        fontsize=14.5,
        fontweight="bold",
        color=theme.text,
        ha="left",
        va="top",
    )
    fig.text(
        0.07,
        y_sub,
        subtitle,
        fontsize=9.3,
        color=theme.muted,
        ha="left",
        va="top",
    )


def fmt1(val: float) -> str:
    """Format to 1 decimal place using round-half-up (avoids 61.35 -> 61.3)."""
    return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def add_footnote(fig: plt.Figure, theme: Theme, text: str, y: float = 0.022) -> None:
    fig.text(
        0.07,
        y,
        text,
        fontsize=8.0,
        color=theme.muted,
        ha="left",
        va="bottom",
    )


def compute_pareto(
    points: list[tuple[str, float, float]],
) -> list[tuple[str, float, float]]:
    """Return non-dominated points (lower RSS x, higher tok/s y), sorted by x."""
    ordered = sorted(points, key=lambda p: (p[1], -p[2]))
    frontier: list[tuple[str, float, float]] = []
    best_y = -float("inf")
    for name, x, y in ordered:
        if y > best_y + 1e-9:
            frontier.append((name, x, y))
            best_y = y
    return frontier


def plot_throughput_scaling(
    summary: dict[tuple[str, int], dict[str, Any]],
    theme: Theme,
    out_path: Path,
) -> None:
    """Chart 1: Grouped bar chart of wall decode tok/s at pos=512."""
    setup_rc(theme)
    fig, ax = plt.subplots(figsize=(10.5, 5.95), dpi=DPI)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.785, bottom=0.165)

    pos = 512
    mlx_base = summary[("mlx_base", pos)]["wall"]
    mlx_mtp = summary[("mlx_mtp", pos)]["wall"]

    groups = [
        ("B=1", mlx_base, False, summary[("v2_b1_base", pos)]["wall"], summary[("v1_b1_base", pos)]["wall"], "v2", mlx_base),
        ("B=1 + MTP", mlx_mtp, False, summary[("v2_b1_mtp", pos)]["wall"], summary[("v1_b1_mtp", pos)]["wall"], "v2", mlx_mtp),
        ("B=4 + MTP\n(default)", mlx_base, True, summary[("v2_b4_mtp", pos)]["wall"], summary[("v1_b4_mtp", pos)]["wall"], "v1", mlx_base),
        ("B=8\n(Metal 4.1 MPP)", mlx_base, True, summary[("v2_b8", pos)]["wall"], summary[("v1_b8", pos)]["wall"], "v1", mlx_base),
    ]

    x = np.arange(len(groups), dtype=float)
    w = 0.255
    offsets = (-w, 0.0, w)

    # 100 tok/s reference line
    ax.axhline(
        100.0,
        color=theme.ref_amber,
        linestyle=(0, (5, 3.5)),
        linewidth=1.25,
        alpha=0.9,
        zorder=1,
    )
    ax.text(
        -0.44,
        102.0,
        "100 tok/s",
        fontsize=8.3,
        fontweight="bold",
        color=theme.ref_amber,
        ha="left",
        va="bottom",
    )

    series_defs = [
        ("mlx", "Official mlx_vlm", theme.mlx),
        ("v2", "bonsai2_llm v2 (Base-243)", theme.v2),
        ("v1", "bonsai2_llm v1 (2-bit)", theme.v1),
    ]

    for gi, (label, mlx_v, is_hatch, v2_v, v1_v, winner, denom) in enumerate(groups):
        vals = (mlx_v, v2_v, v1_v)
        for si, ((key, _, color), val, off) in enumerate(zip(series_defs, vals, offsets)):
            bx = x[gi] + off
            hatched = key == "mlx" and is_hatch
            ax.bar(
                bx,
                val,
                width=w * 0.92,
                color=color,
                edgecolor=theme.hatch_edge if hatched else "none",
                linewidth=0.6 if hatched else 0.0,
                hatch="///" if hatched else None,
                alpha=0.84 if hatched else 0.96,
                zorder=3,
            )
            lbl = f"{fmt1(val)}*" if hatched else fmt1(val)
            ax.text(
                bx,
                val + 1.5,
                lbl,
                fontsize=7.9,
                fontweight="bold" if key == winner else "normal",
                color=theme.text if key == winner else theme.muted,
                ha="center",
                va="bottom",
                zorder=4,
            )
            if key == winner:
                ratio = val / denom
                badge_color = theme.v2 if winner == "v2" else theme.v1
                ax.text(
                    bx,
                    val + 9.2,
                    f"{ratio:.2f}\u00d7",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#FFFFFF" if theme.name == "light" else "#0D1117",
                    ha="center",
                    va="center",
                    zorder=5,
                    bbox=dict(
                        boxstyle="round,pad=0.28,rounding_size=0.35",
                        facecolor=badge_color,
                        edgecolor="none",
                    ),
                )

    # Legend proxies (clean solid swatches)
    leg_handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for _, lbl, c in series_defs]
    ax.legend(
        handles=leg_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        ncol=3,
        frameon=False,
        fontsize=9.0,
        handlelength=1.25,
        handleheight=0.85,
        columnspacing=1.8,
    )

    # Format crossover callout box in open upper-left whitespace
    callout_text = (
        "Format crossover\n"
        "v2 (Base-243) wins B=1 (DRAM-bound)\n"
        "v1 (2-bit) wins B=4 & B=8 (int2b MPP)"
    )
    ax.text(
        -0.37,
        82.0,
        callout_text,
        fontsize=8.3,
        color=theme.text,
        ha="left",
        va="center",
        linespacing=1.42,
        zorder=4,
        bbox=dict(
            boxstyle="round,pad=0.55,rounding_size=0.35",
            facecolor=theme.callout_bg,
            edgecolor=theme.callout_border,
            linewidth=1.0,
        ),
    )

    ax.annotate(
        "",
        xy=(1.50, 66.0),
        xytext=(1.08, 75.5),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.28,head_length=0.45",
            color=theme.callout_border,
            lw=1.15,
            connectionstyle="arc3,rad=-0.16",
        ),
        zorder=4,
    )

    style_axes(ax, theme, axis_grid="y")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.8, fontweight="bold", color=theme.text)
    ax.set_ylabel("Decode wall throughput (tok/s)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylim(0, 127)
    ax.set_xlim(-0.50, 3.50)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.tick_params(axis="y", labelsize=8.8)

    add_title_and_subtitle(
        fig,
        theme,
        "Throughput Scaling at pos=512: Single-Stream to B=8 MPP",
        SUBTITLE_BASE,
    )
    add_footnote(
        fig,
        theme,
        "*mlx_vlm is single-stream only; B=1 base (29.8 tok/s) is shown as the aggregate "
        "throughput baseline. Wall tok/s median across interleaved runs.",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_speed_vs_memory(
    summary: dict[tuple[str, int], dict[str, Any]],
    theme: Theme,
    out_path: Path,
) -> None:
    """Chart 2: Speed vs Peak RSS efficiency frontier at pos=2048."""
    setup_rc(theme)
    fig, ax = plt.subplots(figsize=(10.5, 5.95), dpi=DPI)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.79, bottom=0.155)

    pos = 2048
    configs = [
        ("mlx_base", "mlx_vlm base", theme.mlx, "s", 66),
        ("mlx_mtp", "mlx_vlm + MTP", theme.mlx, "D", 64),
        ("v2_b1_base", "v2 B=1", theme.v2, "o", 72),
        ("v2_b1_mtp", "v2 B=1+MTP", theme.v2, "o", 96),
        ("v2_b4_mtp", "v2 B=4+MTP", theme.v2, "o", 72),
        ("v2_b8", "v2 B=8 MPP", theme.v2, "o", 76),
        ("v1_b1_base", "v1 B=1", theme.v1, "^", 76),
        ("v1_b1_mtp", "v1 B=1+MTP", theme.v1, "^", 78),
        ("v1_b4_mtp", "v1 B=4+MTP", theme.v1, "^", 78),
        ("v1_b8", "v1 B=8 MPP", theme.v1, "^", 104),
    ]

    pts: list[tuple[str, float, float]] = []
    coords: dict[str, tuple[float, float]] = {}
    for cfg, _, _, _, _ in configs:
        row = summary[(cfg, pos)]
        x_val = float(row["rss_max"])
        y_val = float(row["wall"])
        pts.append((cfg, x_val, y_val))
        coords[cfg] = (x_val, y_val)

    # Dynamic Pareto frontier
    frontier = compute_pareto(pts)
    fx = [p[1] for p in frontier]
    fy = [p[2] for p in frontier]
    ax.plot(
        fx,
        fy,
        linestyle=(0, (4.5, 3.5)),
        linewidth=1.45,
        color=theme.pareto,
        alpha=0.72,
        zorder=2,
        label="Pareto frontier",
    )

    # Subtle 100 tok/s reference line
    ax.axhline(
        100.0,
        color=theme.ref_amber,
        linestyle=(0, (5, 3.5)),
        linewidth=1.05,
        alpha=0.72,
        zorder=1,
    )
    ax.text(
        5.38,
        101.4,
        "100 tok/s",
        fontsize=7.9,
        fontweight="bold",
        color=theme.ref_amber,
        ha="left",
        va="bottom",
    )

    # Hero halos
    for hero_cfg, halo_color in [("v2_b1_mtp", theme.v2), ("v1_b8", theme.v1)]:
        hx, hy = coords[hero_cfg]
        ax.scatter(
            [hx],
            [hy],
            s=310,
            facecolors="none",
            edgecolors=halo_color,
            linewidths=1.8,
            alpha=0.55,
            zorder=3,
        )

    # Plot all 10 markers
    edge_col = "#FFFFFF" if theme.name == "light" else "#0D1117"
    for cfg, _, color, marker, size in configs:
        px, py = coords[cfg]
        ax.scatter(
            [px],
            [py],
            s=size,
            color=color,
            marker=marker,
            edgecolors=edge_col,
            linewidths=0.9,
            zorder=4,
        )

    # Non-hero direct labels with careful offsets
    offsets = {
        "v2_b1_base": (0, -14, "center", "top"),
        "v1_b1_base": (0, -14, "center", "top"),
        "v2_b8": (0, -14, "center", "top"),
        "v2_b4_mtp": (10, -2, "left", "center"),
        "v1_b1_mtp": (10, -2, "left", "center"),
        "mlx_base": (0, -13, "center", "top"),
        "v1_b4_mtp": (10, 0, "left", "center"),
        "mlx_mtp": (0, 12, "center", "bottom"),
    }
    for cfg, label, _, _, _ in configs:
        if cfg not in offsets:
            continue
        dx, dy, ha, va = offsets[cfg]
        px, py = coords[cfg]
        ax.annotate(
            f"{label}\n{fmt1(py)}",
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.7,
            color=theme.muted if cfg.startswith("mlx") else theme.text,
            ha=ha,
            va=va,
            linespacing=1.18,
            zorder=5,
        )

    # Dynamic hero callouts
    v2x, v2y = coords["v2_b1_mtp"]
    mx, my = coords["mlx_mtp"]
    v2_max_8k = max(summary[("v2_b1_mtp", p)]["rss_max"] for p in (512, 2048, 8192))
    v1x, v1y = coords["v1_b8"]
    v1_512 = summary[("v1_b8", 512)]["wall"]
    v1_max_8k = max(summary[("v1_b8", p)]["rss_max"] for p in (512, 2048, 4096, 8192))

    ax.annotate(
        f"v2 B=1+MTP\n{fmt1(v2y)} tok/s \u00b7 {v2x:.2f} GiB\n"
        f"{v2y / my:.2f}\u00d7 faster, {mx - v2x:.2f} GiB smaller\n"
        f"vs MLX+MTP (\u2264{v2_max_8k:.2f} GiB @ 8K)",
        xy=(v2x, v2y),
        xytext=(5.40, 79.0),
        fontsize=7.85,
        color=theme.text,
        ha="left",
        va="center",
        linespacing=1.32,
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.45,rounding_size=0.35",
            facecolor=theme.callout_bg,
            edgecolor=theme.v2,
            linewidth=1.1,
        ),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=theme.v2, lw=1.05, shrinkB=11),
    )

    ax.annotate(
        f"v1 B=8 MPP\n{fmt1(v1y)} tok/s \u00b7 {v1x:.2f} GiB\n"
        f"({fmt1(v1_512)} @ 512; {v1_max_8k:.2f} GiB max @ 8K)",
        xy=(v1x, v1y),
        xytext=(8.65, 113.8),
        fontsize=7.85,
        color=theme.text,
        ha="center",
        va="center",
        linespacing=1.32,
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.45,rounding_size=0.35",
            facecolor=theme.badge_bg,
            edgecolor=theme.v1,
            linewidth=1.1,
        ),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=theme.v1, lw=1.05, shrinkB=12),
    )

    # Directional cue + legend
    ax.text(
        5.40,
        112.5,
        "\u2196 Faster & lower memory",
        fontsize=8.6,
        fontweight="bold",
        color=theme.muted,
        ha="left",
        va="center",
    )

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", label="v2 (Base-243)", markerfacecolor=theme.v2, markeredgecolor="none", markersize=8.5),
        Line2D([0], [0], marker="^", linestyle="None", label="v1 (2-bit)", markerfacecolor=theme.v1, markeredgecolor="none", markersize=9),
        Line2D([0], [0], marker="s", linestyle="None", label="mlx_vlm base", markerfacecolor=theme.mlx, markeredgecolor="none", markersize=7.5),
        Line2D([0], [0], marker="D", linestyle="None", label="mlx_vlm + MTP", markerfacecolor=theme.mlx, markeredgecolor="none", markersize=7.0),
        Line2D([0], [0], color=theme.pareto, linestyle=(0, (4.5, 3.5)), lw=1.45, label="Pareto frontier"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        ncol=5,
        frameon=False,
        fontsize=8.3,
        handletextpad=0.5,
        columnspacing=1.25,
    )

    style_axes(ax, theme, axis_grid="y")
    ax.grid(True, axis="x", color=theme.grid, linewidth=0.6, alpha=0.6)
    ax.set_xlabel("Peak RSS (GiB)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Decode wall throughput (tok/s)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_xlim(5.30, 9.85)
    ax.set_ylim(18, 122)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.tick_params(labelsize=8.8)

    add_title_and_subtitle(
        fig,
        theme,
        "Speed vs. Peak Memory Frontier (pos=2048 Matched Runs)",
        "pos=2048 matched runs \u00b7 Apple M5 Pro 48 GB \u00b7 Ternary-Bonsai-2.5-27B \u00b7 /usr/bin/time -l max RSS",
    )
    add_footnote(
        fig,
        theme,
        f"B=4/B=8 show aggregate decode tok/s; max RSS across 512\u20138192 is "
        f"{v2_max_8k:.2f} GiB (v2 B=1+MTP) and {v1_max_8k:.2f} GiB (v1 B=8 MPP).",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_context_scaling(
    summary: dict[tuple[str, int], dict[str, Any]],
    theme: Theme,
    out_path: Path,
) -> None:
    """Chart 3: Context-length stability across pos = 512 -> 8192."""
    setup_rc(theme)
    fig, ax = plt.subplots(figsize=(10.5, 5.75), dpi=DPI)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.80, bottom=0.16)

    positions_all = [512, 2048, 4096, 8192]
    mlx_base_8k = summary[("mlx_base", 8192)]["wall"]
    mlx_mtp_8k = summary[("mlx_mtp", 8192)]["wall"]

    series = [
        ("v1_b8", "v1 B=8 MPP", theme.v1, "^", "-", 2.3, [512, 2048, 4096, 8192], mlx_base_8k, ""),
        ("v1_b4_mtp", "v1 B=4+MTP", theme.v1, "s", "--", 1.9, [512, 2048, 8192], mlx_base_8k, ""),
        ("v2_b1_mtp", "v2 B=1+MTP", theme.v2, "o", "-", 2.2, [512, 2048, 8192], mlx_mtp_8k, " vs MLX MTP"),
        ("mlx_mtp", "mlx_vlm +MTP", theme.mlx, "D", "-", 1.8, [512, 2048, 4096, 8192], None, ""),
        ("mlx_base", "mlx_vlm base", theme.mlx, "s", "--", 1.6, [512, 2048, 4096, 8192], None, ""),
    ]

    ax.axhline(
        100.0,
        color=theme.ref_amber,
        linestyle=(0, (5, 3.5)),
        linewidth=1.15,
        alpha=0.85,
        zorder=1,
    )
    ax.text(
        25400,
        101.8,
        "100 tok/s",
        fontsize=8.2,
        fontweight="bold",
        color=theme.ref_amber,
        ha="right",
        va="bottom",
    )

    edge_col = "#FFFFFF" if theme.name == "light" else "#0D1117"
    for cfg, label, color, marker, ls, lw, xs, denom, suffix in series:
        ys = [summary[(cfg, p)]["wall"] for p in xs]
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=6.6,
            markeredgecolor=edge_col,
            markeredgewidth=0.85,
            zorder=3,
        )
        end_y = ys[-1]
        if denom is not None:
            ratio = end_y / denom
            end_lbl = f"{label} \u00b7 {fmt1(end_y)} ({ratio:.2f}\u00d7{suffix})"
        else:
            end_lbl = f"{label} \u00b7 {fmt1(end_y)}"
        ax.text(
            8750,
            end_y,
            end_lbl,
            fontsize=8.3,
            fontweight="bold" if denom is not None else "normal",
            color=theme.text if denom is not None else theme.muted,
            ha="left",
            va="center",
        )
        # Subtle numeric labels at pos=512 and pos=2048
        y_offsets = {"v1_b8": 4.2, "v1_b4_mtp": 3.8, "v2_b1_mtp": 3.8, "mlx_mtp": 3.5, "mlx_base": -4.8}
        dy = y_offsets[cfg]
        va_lbl = "bottom" if dy > 0 else "top"
        for p, yv in zip(xs, ys):
            if p in (512, 2048):
                ax.text(
                    p,
                    yv + dy * 0.65,
                    fmt1(yv),
                    fontsize=7.3,
                    color=theme.muted if cfg.startswith("mlx") else theme.text,
                    ha="center",
                    va=va_lbl,
                    alpha=0.88,
                )

    ax.set_xscale("log", base=2)
    ax.set_xticks(positions_all)
    ax.set_xticklabels([str(p) for p in positions_all], fontsize=9.5, fontweight="bold", color=theme.text)
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(420, 26500)
    ax.set_ylim(18, 115)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.tick_params(axis="y", labelsize=8.8)

    style_axes(ax, theme, axis_grid="y")
    ax.set_xlabel("Context length (prompt tokens, log\u2082 scale)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Decode wall throughput (tok/s)", fontsize=9.8, fontweight="bold", labelpad=8)

    add_title_and_subtitle(
        fig,
        theme,
        "Context-Length Stability (pos = 512 \u2192 8192)",
        SUBTITLE_BASE,
    )
    add_footnote(
        fig,
        theme,
        "Markers show measured positions only (B=4+MTP and v2 B=1+MTP measured at 512, 2048, 8192). "
        "Speedups at pos=8192 vs mlx_vlm base except v2 B=1+MTP (vs mlx_vlm +MTP).",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary(DATA_PATH)
    for theme_name, theme in THEMES.items():
        plot_throughput_scaling(summary, theme, OUT_DIR / f"throughput_scaling_{theme_name}.png")
        plot_speed_vs_memory(summary, theme, OUT_DIR / f"speed_vs_memory_{theme_name}.png")
        plot_context_scaling(summary, theme, OUT_DIR / f"context_scaling_{theme_name}.png")
    print(f"Generated 6 charts in {OUT_DIR.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
