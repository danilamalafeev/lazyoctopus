#!/usr/bin/env python3
"""Generate publication-grade Apple M5 Pro scaling ladder & 27B MTP v2 plot."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_path = pathlib.Path("plots/scaling_ladder_m5pro.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Live End-to-End Decode Ladder (1B -> 27B)
    models = [
        "Bonsai-2.5-27B\n(Base M=1)",
        "Bonsai-2.5-27B\n(+Adaptive MTP)",
        "Ternary-Bonsai-8B\n(Qwen3, untied)",
        "Ternary-Bonsai-2-4B\n(GDN+Attn, had=512)",
        "Ternary-Bonsai-4B\n(Qwen3, g128)",
        "BitNet-b1.58-2B-4T\n(ReLU²+SubLN)",
        "Ternary-Bonsai-1.7B\n(Qwen3, g128)",
        "Falcon-E-1B-Instruct\n(Llama, base243)",
    ]
    gpu_tps = np.array([32.8, 57.5, 114.8, 151.6, 198.5, 301.1, 401.3, 423.6])
    wall_tps = np.array([32.7, 56.3, 114.7, 151.4, 198.1, 300.3, 399.0, 422.6])

    y = np.arange(len(models))
    h = 0.36
    b_gpu = ax1.barh(y + h / 2, gpu_tps, height=h, color="#0F766E", label="GPU tok/s", zorder=3)
    b_wall = ax1.barh(y - h / 2, wall_tps, height=h, color="#38BDF8", label="Wall-clock tok/s", zorder=3)

    # Highlight MTP bar subtly
    b_gpu[1].set_color("#D97706")
    b_wall[1].set_color("#FBBF24")

    for i, (g, w) in enumerate(zip(gpu_tps, wall_tps)):
        ax1.text(g + 6, y[i] + h / 2, f"{g:.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A")
        ax1.text(w + 6, y[i] - h / 2, f"{w:.1f}", va="center", ha="left", fontsize=8.0, color="#475569")

    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=8.8, color="#1E293B")
    ax1.set_xlabel("Decode Throughput (tokens / sec, higher is better)", fontsize=9.8, color="#334155")
    ax1.set_title("A. Live End-to-End Decode Ladder (1B → 27B)", pad=12, color="#0F172A")
    ax1.set_xlim(0, 495)
    ax1.grid(axis="x", linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)

    # Panel B: 27B + MTP v2 Speculative Sweep (GPU tok/s, exact parity 12/12)
    cats = ["Apollo\n(64 tok)", "Chat\n(96 tok)", "ChatCode\n(96 tok)"]
    x = np.arange(len(cats))
    bw = 0.19
    s_base = [32.8, 32.6, 32.6]
    s_k1 = [47.6, 48.1, 52.8]
    s_k2 = [51.6, 49.9, 55.2]
    s_adapt = [51.5, 51.5, 57.5]

    series = [
        ("Base (M=1)", s_base, "#64748B"),
        ("MTP K=1 (M=2)", s_k1, "#0EA5E9"),
        ("MTP K=2 (M=3)", s_k2, "#D97706"),
        ("Adaptive K∈{1,2}", s_adapt, "#0F766E"),
    ]
    for idx, (label, vals, col) in enumerate(series):
        offset = (idx - 1.5) * bw
        bars = ax2.bar(x + offset, vals, width=bw, color=col, label=label, zorder=3, edgecolor="#FFFFFF", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=7.3, color="#1E293B", fontweight="bold" if idx == 3 else "normal")

    # Peak speedup & accept callouts
    callouts = [
        (0 + 1.5 * bw, 51.5 + 5.8, "1.57×\n74% acc"),
        (1 + 1.5 * bw, 51.5 + 5.8, "1.58×\n73% acc"),
        (2 + 1.5 * bw, 57.5 + 5.8, "1.76×\n84% acc"),
    ]
    for cx, cy, txt in callouts:
        ax2.text(cx, cy, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                 color="#92400E", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF3C7", edgecolor="#F59E0B", linewidth=0.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.5, color="#1E293B")
    ax2.set_ylabel("GPU Decode Throughput (tokens / sec)", fontsize=9.8, color="#334155")
    ax2.set_title("B. Ternary-Bonsai-2.5-27B + MTP v2 Sweep", pad=12, color="#0F172A")
    ax2.set_ylim(0, 79)
    ax2.grid(axis="y", linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.1)

    fig.suptitle("Ternary Metal Engine — Apple M5 Pro (20 GPU Cores, 48 GB Unified Memory, 289.3 GB/s Ceiling)",
                 fontsize=13.5, fontweight="bold", color="#0F172A", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
