#!/usr/bin/env python3
"""Render head-to-head Apple M5 Pro comparison: Ours vs Official MLX & llama.cpp Metal."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_path = pathlib.Path("plots/vs_mlx_llamacpp_m5pro.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.02, 1.18]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Ternary-Bonsai-2.5-27B vs Official MLX (mlx-vlm + PrismML runtime)
    cats = ["Apollo\n(64 tok)", "Chat\n(96 tok)", "ChatCode\n(96 tok)"]
    x = np.arange(len(cats))
    bw = 0.19
    series = [
        ("MLX Base (M=1)",       [29.8, 29.2, 28.2], "#94A3B8"),
        ("MLX Best MTP",         [36.8, 37.3, 43.5], "#64748B"),
        ("Ours Adapt MTP (Wall)",[50.4, 50.4, 56.3], "#F59E0B"),
        ("Ours Adapt MTP (GPU)", [51.5, 51.5, 57.5], "#0F766E"),
    ]
    for idx, (label, vals, col) in enumerate(series):
        off = (idx - 1.5) * bw
        bars = ax1.bar(x + off, vals, width=bw, color=col, label=label, zorder=3, edgecolor="#FFFFFF", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=7.6,
                     fontweight="bold" if idx >= 2 else "normal", color="#0F172A")

    callouts = [
        (0 + 1.0 * bw, 51.5 + 4.8, "1.37× wall\n1.40× GPU\n(vs MLX K=1)"),
        (1 + 1.0 * bw, 51.5 + 4.8, "1.35× wall\n1.38× GPU\n(vs MLX K=1)"),
        (2 + 1.0 * bw, 57.5 + 4.8, "1.29× wall\n1.32× GPU\n(vs MLX K=2)"),
    ]
    for cx, cy, txt in callouts:
        ax1.text(cx, cy, txt, ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                 color="#065F46", bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.4, color="#1E293B")
    ax1.set_ylabel("Decode Throughput (tokens / sec)", fontsize=9.6, color="#334155")
    ax1.set_title("A. Ternary-Bonsai-2.5-27B: Ours vs Official MLX", pad=12, color="#0F172A")
    ax1.set_ylim(0, 79)
    ax1.grid(axis="y", linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.1)

    # Panel B: Relative Speedup vs Official MLX & llama.cpp Metal (1.00x baseline)
    labels = [
        "Bonsai-8B vs MLX",
        "Bonsai-4B vs MLX",
        "Bonsai-1.7B vs MLX",
        "Bonsai-2-4B vs MLX",
        "27B ChatCode Adapt vs MLX",
        "27B Chat Adapt vs MLX",
        "27B Apollo Adapt vs MLX",
        "Falcon-E-1B vs llama.cpp Q2_K",
        "Falcon-E-1B vs llama.cpp Q4_K_M",
    ]
    wall_sp = np.array([1.09, 1.15, 1.18, 1.29, 1.29, 1.35, 1.37, 1.64, 2.15])
    gpu_sp  = np.array([1.09, 1.15, 1.18, 1.29, 1.32, 1.38, 1.40, 1.65, 2.16])
    y = np.arange(len(labels))
    h = 0.36

    ax2.barh(y + h / 2, gpu_sp, height=h, color="#0F766E", label="GPU speedup (×)", zorder=3)
    ax2.barh(y - h / 2, wall_sp, height=h, color="#38BDF8", label="Wall-clock speedup (×)", zorder=3)
    ax2.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.25, zorder=4, label="Baseline parity (1.00×)")

    for i, (g, w) in enumerate(zip(gpu_sp, wall_sp)):
        ax2.text(g + 0.025, y[i] + h / 2, f"{g:.2f}×", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0F172A")
        ax2.text(w + 0.025, y[i] - h / 2, f"{w:.2f}×", va="center", ha="left", fontsize=7.4, color="#475569")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.6, color="#1E293B")
    ax2.set_xlabel("Relative Decode Speedup (>1.00× = faster than baseline)", fontsize=9.6, color="#334155")
    ax2.set_title("B. Speedup vs Official MLX & llama.cpp (Ollama Backend)", pad=12, color="#0F172A")
    ax2.set_xlim(0, 2.48)
    ax2.grid(axis="x", linestyle="--", alpha=0.55, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    fig.suptitle("Head-to-Head on Apple M5 Pro — Ours vs Official MLX (0.32.x) & llama.cpp Metal (ggml 0.25.3)",
                 fontsize=13.2, fontweight="bold", color="#0F172A", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
