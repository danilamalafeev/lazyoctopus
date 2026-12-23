#!/usr/bin/env python3
"""Plot dual-ternary kernel sweep and small-M decode speedup charts."""

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

PREFERRED_SHAPES = ["4096x14336", "14336x4096", "5120x17408"]
M_TICKS_FULL = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
M_TICKS_DECODE = [1, 2, 4, 8, 16, 32]
PALETTE = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00"]
MARKERS = ["s", "^", "D", "v", "P", "X"]


def _num(val):
    text = "" if val is None else str(val).strip()
    if not text or text.lower() in {"none", "nan", "n/a", "na", "null", "-"}:
        return None
    try:
        return x if math.isfinite(x := float(text)) else None
    except ValueError:
        return None


def load_results(csv_path: Path):
    by_shape, seen_shapes, seen_kernels = defaultdict(list), [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items() if k}
            shape, kernel, m_val = row.get("shape", ""), row.get("kernel", ""), _num(row.get("M"))
            if not shape or not kernel or m_val is None:
                continue
            rec = {k: _num(row.get(k)) for k in ("latency_us", "eff_gbps", "tflops", "speedup_vs_2bit", "bw_ceiling_gbps", "m_crossover")}
            rec.update(shape=shape, kernel=kernel, M=int(round(m_val)), N=int(_num(row.get("N")) or 0), K=int(_num(row.get("K")) or 0))
            by_shape[shape].append(rec)
            if shape not in seen_shapes: seen_shapes.append(shape)
            if kernel not in seen_kernels: seen_kernels.append(kernel)
    shapes = [s for s in PREFERRED_SHAPES if s in seen_shapes] + [s for s in seen_shapes if s not in PREFERRED_SHAPES]
    kernels = [k for k in seen_kernels if k != "dual_auto"] + (["dual_auto"] if "dual_auto" in seen_kernels else [])
    return by_shape, shapes, kernels


def style_for(kernel: str, idx: int) -> dict:
    if kernel == "dual_auto":
        return dict(color="#111827", lw=2.7, marker="o", ms=6.0, mfc="#FFFFFF", mew=1.9, ls=(0, (5, 1.8)), zorder=6)
    if "2bit" in kernel.lower():
        return dict(color="#64748B", lw=1.7, marker="x", ms=5.4, mew=1.5, ls=":", zorder=3)
    return dict(color=PALETTE[idx % len(PALETTE)], lw=1.9, marker=MARKERS[idx % len(MARKERS)], ms=4.8, ls="-", zorder=4)


def configure_ax(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(ticks[0] * 0.80, ticks[-1] * 1.25)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.32)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.2)


def resolve_crossover(rows):
    ms = sorted({r["M"] for r in rows})
    m_cross = next((r["m_crossover"] for r in rows if r["m_crossover"] and r["m_crossover"] > 0), None)
    cands = [r for r in rows if r["kernel"] != "dual_auto" and "2bit" not in r["kernel"].lower()] or [r for r in rows if r["kernel"] != "dual_auto"] or rows
    winners = [max(at, key=lambda r: r["tflops"])["kernel"] for m in ms if (at := [r for r in cands if r["M"] == m and r["tflops"] is not None])]
    dom = Counter(winners).most_common(1)[0][0] if winners else None
    if m_cross is not None and ms[0] <= m_cross <= ms[-1] and not (m_cross == ms[0] and len(set(winners)) <= 1):
        return m_cross, None
    return None, (f"Single layout dominates all M\n({dom})" if dom else "Single layout dominates all M")


def _finalize_fig(fig, hmap, title: str, leg_y: float, top_rect: float, out_path: Path):
    lkeys = (["dual_auto"] if "dual_auto" in hmap else []) + [k for k in hmap if k != "dual_auto"]
    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.985)
    if lkeys:
        fig.legend([hmap[k] for k in lkeys], lkeys, loc="upper center", ncol=min(6, len(lkeys)), frameon=True, fontsize=8.9, bbox_to_anchor=(0.5, leg_y))
    fig.tight_layout(rect=[0, 0, 1, top_rect])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_sweep(by_shape, shapes, kernels, out_path: Path):
    ncols = max(1, len(shapes))
    fig, axes = plt.subplots(2, ncols, figsize=(5.5 * ncols, 8.2), squeeze=False)
    sidx = {k: i for i, k in enumerate(k for k in kernels if k != "dual_auto" and "2bit" not in k.lower())}
    hmap = {}
    for col, shape in enumerate(shapes):
        rows, ax_tf, ax_bw = by_shape[shape], axes[0][col], axes[1][col]
        max_tf = max_bw = 0.0
        for kernel in kernels:
            krows = sorted((r for r in rows if r["kernel"] == kernel), key=lambda r: r["M"])
            st = style_for(kernel, sidx.get(kernel, 0))
            if tf := [(r["M"], r["tflops"]) for r in krows if r["tflops"] is not None]:
                max_tf = max(max_tf, max(y for _, y in tf))
                hmap.setdefault(kernel, ax_tf.plot(*zip(*tf), label=kernel, **st)[0])
            if bw := [(r["M"], r["eff_gbps"]) for r in krows if r["eff_gbps"] is not None]:
                max_bw = max(max_bw, max(y for _, y in bw))
                ax_bw.plot(*zip(*bw), label=kernel, **st)
        configure_ax(ax_tf, M_TICKS_FULL)
        configure_ax(ax_bw, M_TICKS_FULL)
        ax_tf.set_title(f"{shape}  (N={rows[0]['N']}, K={rows[0]['K']})", fontsize=10.5, fontweight="bold", pad=8)
        ax_tf.set_ylim(0, max(max_tf, 0.1) * 1.18)
        m_cross, dom_msg = resolve_crossover(rows)
        if m_cross is not None:
            ax_tf.axvline(m_cross, color="#DC2626", ls="--", lw=1.5, alpha=0.88, zorder=5)
            x_txt, ha = (m_cross * 0.88, "right") if m_cross >= 256 else (m_cross * 1.12, "left")
            ax_tf.text(x_txt, ax_tf.get_ylim()[1] * 0.92, f"M* = {m_cross:g}", color="#B91C1C", fontsize=8.5, fontweight="bold",
                       va="top", ha=ha, bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", alpha=0.92))
        else:
            ax_tf.text(0.04, 0.93, dom_msg, transform=ax_tf.transAxes, fontsize=8.2, fontweight="semibold", va="top", ha="left",
                       color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec="#93C5FD", alpha=0.92))
        ceil = next((r["bw_ceiling_gbps"] for r in rows if r["bw_ceiling_gbps"] and r["bw_ceiling_gbps"] > 0), None)
        ax_bw.set_ylim(0, max(max_bw, ceil or 0.0, 1.0) * 1.16)
        if ceil is not None:
            hmap.setdefault("DRAM Read Ceiling", ax_bw.axhline(ceil, color="#DC2626", ls="--", lw=1.5, alpha=0.88, zorder=2))
            ax_bw.text(1.05, ceil * 1.02, f"DRAM Read Ceiling ({ceil:.0f} GB/s)", color="#B91C1C", fontsize=8.0, fontweight="semibold")
        ax_bw.set_xlabel("Batch Size M", fontsize=9.5)
        if col == 0:
            ax_tf.set_ylabel("Compute Throughput (TFLOP/s)", fontsize=9.5)
            ax_bw.set_ylabel("Effective Memory Bandwidth (GB/s)", fontsize=9.5)
    _finalize_fig(fig, hmap, "Dual-Ternary Weight Layout Sweep Across Batch Size M", 0.94, 0.895, out_path)


def plot_decode_speedup(by_shape, shapes, kernels, out_path: Path):
    ncols = max(1, len(shapes))
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.7), squeeze=False)
    sidx = {k: i for i, k in enumerate(k for k in kernels if k != "dual_auto" and "2bit" not in k.lower())}
    hmap = {}
    for col, shape in enumerate(shapes):
        ax, rows = axes[0][col], [r for r in by_shape[shape] if 1 <= r["M"] <= 32]
        base = {r["M"]: r["latency_us"] for r in rows if "2bit" in r["kernel"].lower() and r["latency_us"]}
        min_sp, max_sp = 1.0, 1.0
        for kernel in kernels:
            krows = sorted((r for r in rows if r["kernel"] == kernel), key=lambda r: r["M"])
            pts = [(r["M"], r["speedup_vs_2bit"] if r["speedup_vs_2bit"] is not None else (base[r["M"]] / r["latency_us"] if r["M"] in base and r["latency_us"] else None)) for r in krows]
            if pts := [(m, s) for m, s in pts if s is not None]:
                min_sp, max_sp = min(min_sp, min(s for _, s in pts)), max(max_sp, max(s for _, s in pts))
                hmap.setdefault(kernel, ax.plot(*zip(*pts), label=kernel, **style_for(kernel, sidx.get(kernel, 0)))[0])
        configure_ax(ax, M_TICKS_DECODE)
        hmap.setdefault("1.0x Baseline (2-bit)", ax.axhline(1.0, color="#DC2626", ls="--", lw=1.4, alpha=0.85, zorder=2))
        ax.set_ylim(max(0.0, min(0.85, min_sp * 0.90)), max(1.18, max_sp * 1.12))
        ax.set_title(shape, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Batch Size M (Decode / Small-Batch)", fontsize=9.5)
        if col == 0:
            ax.set_ylabel("Speedup vs 2-bit GEMV (x)", fontsize=9.5)
    _finalize_fig(fig, hmap, "Small-Batch Decode Speedup vs 2-bit GEMV (M = 1..32)", 0.91, 0.83, out_path)


def main():
    parser = argparse.ArgumentParser(description="Plot dual-ternary benchmark results.")
    parser.add_argument("--csv", type=Path, default=Path("results.csv"), help="Input CSV file path")
    parser.add_argument("--out-dir", type=Path, default=Path("plots"), help="Output directory for PNG plots")
    args = parser.parse_args()
    by_shape, shapes, kernels = load_results(args.csv)
    if not shapes: raise SystemExit(f"No valid benchmark rows found in {args.csv}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_sweep(by_shape, shapes, kernels, args.out_dir / "dual_ternary_sweep.png")
    plot_decode_speedup(by_shape, shapes, kernels, args.out_dir / "decode_speedup_vs_2bit.png")

if __name__ == "__main__":
    main()
