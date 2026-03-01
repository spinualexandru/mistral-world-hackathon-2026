"""Generate benchmark-style grouped bar charts for the project."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def model_comparison_chart():
    """Base vs v1 vs v2 vs v3 across key metrics."""
    from matplotlib.gridspec import GridSpec

    models = ["Base\nMinistral 3B", "LoRA v1\n3 epochs", "LoRA v2\n15 epochs", "LoRA v3\n8 epochs"]
    colors = ["#6E7282", "#FFAA5C", "#F05A28", "#C41E3A"]

    metrics = {
        "Parse Rate (%)": [0, 75, 100, 100],
        "Joint Coverage (%)": [0, 77, 100, 100],
        "Eval Loss": [None, 0.214, 0.207, 0.137],
        "Overall MPJPE": [None, None, 1.78, 1.51],
        "Body MPJPE": [None, None, 0.31, 0.30],
    }

    fig = plt.figure(figsize=(18, 7))
    fig.patch.set_facecolor("#FDF6F0")
    gs = GridSpec(1, len(metrics), figure=fig, wspace=0.35)

    for col, (metric_name, values) in enumerate(metrics.items()):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor("#FDF6F0")

        # Filter out None values but keep positions
        bar_vals = [v if v is not None else 0 for v in values]
        bar_colors = [colors[i] if values[i] is not None else "#E0E0E0" for i in range(len(values))]
        bar_alpha = [1.0 if values[i] is not None else 0.3 for i in range(len(values))]

        bars = ax.bar(
            range(len(models)), bar_vals,
            color=bar_colors, edgecolor="none", zorder=3, width=0.6,
        )
        for bar, a in zip(bars, bar_alpha):
            bar.set_alpha(a)

        # Value annotations
        for i, (bar, val) in enumerate(zip(bars, values)):
            if val is not None:
                label = f"{val:.0f}" if val == int(val) else f"{val:.3f}" if val < 1 else f"{val:.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (max(bar_vals) * 0.03 + 0.01),
                    label,
                    ha="center", va="bottom",
                    fontsize=10, fontweight="bold",
                    color=colors[i],
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    max(bar_vals) * 0.02 + 0.01 if max(bar_vals) > 0 else 0.05,
                    "N/A",
                    ha="center", va="bottom",
                    fontsize=9, color="#999",
                )

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=8)
        ax.set_title(metric_name, fontsize=11, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # For loss/error metrics: lower is better — annotate and use downward arrow
        if "Loss" in metric_name or "MPJPE" in metric_name:
            top = max(v for v in values if v is not None) * 1.35
            ax.set_ylim(top=top)
            ax.text(
                0.5, 0.97, "\u2193 lower is better",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color="#888", fontstyle="italic",
            )

    fig.suptitle(
        "2D→3D Model Comparison — Ministral 3B",
        fontsize=18, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig("output/model_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved to output/model_comparison.png")
    plt.close()


def training_comparison_chart():
    """Eval loss across all training runs."""
    v2_epochs = list(range(1, 16))
    v2_eval = [0.2563, 0.2307, 0.2184, 0.2126, 0.2094, 0.2072, 0.2066,
               0.2098, 0.2110, 0.2204, 0.2345, 0.2562, 0.2853, 0.3061, 0.3133]

    v3_epochs = list(range(1, 9))
    v3_eval = [0.2633, 0.2198, 0.1970, 0.1668, 0.1430, 0.1368, 0.1399, 0.1462]

    v4_epochs = list(range(1, 9))
    v4_eval = [0.2628, 0.2340, 0.2206, 0.2125, 0.2060, 0.2026, 0.2032, 0.2048]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.patch.set_facecolor("#FDF6F0")
    ax.set_facecolor("#FDF6F0")

    ax.plot(v2_epochs, v2_eval, "o-", color="#F05A28", linewidth=2, markersize=5,
            label="v2 — 2D→3D (2500 samples, 15 ep)")
    ax.plot(v3_epochs, v3_eval, "s-", color="#C41E3A", linewidth=2, markersize=5,
            label="v3 — 2D→3D (2000 samples, 8 ep)")
    ax.plot(v4_epochs, v4_eval, "D-", color="#2E86AB", linewidth=2, markersize=5,
            label="v4 — text→3D (3400 samples, 8 ep)")

    # Mark best epochs
    v2_best = int(np.argmin(v2_eval))
    v3_best = int(np.argmin(v3_eval))
    v4_best = int(np.argmin(v4_eval))

    ax.annotate(
        f"{v2_eval[v2_best]:.4f}",
        xy=(v2_epochs[v2_best], v2_eval[v2_best]),
        xytext=(v2_epochs[v2_best] + 1.2, v2_eval[v2_best] + 0.005),
        fontsize=9, fontweight="bold", color="#F05A28",
        arrowprops=dict(arrowstyle="->", color="#F05A28", lw=1.2),
    )
    ax.annotate(
        f"{v3_eval[v3_best]:.4f}",
        xy=(v3_epochs[v3_best], v3_eval[v3_best]),
        xytext=(v3_epochs[v3_best] + 1.2, v3_eval[v3_best] - 0.012),
        fontsize=9, fontweight="bold", color="#C41E3A",
        arrowprops=dict(arrowstyle="->", color="#C41E3A", lw=1.2),
    )
    ax.annotate(
        f"{v4_eval[v4_best]:.4f}",
        xy=(v4_epochs[v4_best], v4_eval[v4_best]),
        xytext=(v4_epochs[v4_best] - 2.5, v4_eval[v4_best] - 0.012),
        fontsize=9, fontweight="bold", color="#2E86AB",
        arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=1.2),
    )

    # Mark v2 overfitting zone
    ax.axvspan(v2_best + 1.5, 15.5, alpha=0.06, color="red", zorder=0)
    ax.text(12, max(v2_eval) - 0.005, "overfitting", fontsize=9, color="red", alpha=0.5, ha="center")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Eval Loss", fontsize=12)
    ax.set_title("Training Progress — Eval Loss Across Runs", fontsize=16, fontweight="bold", pad=15)
    ax.set_xticks(range(1, 16))
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("output/training_progress.png", dpi=150, bbox_inches="tight")
    print("Saved to output/training_progress.png")
    plt.close()


def bodypart_chart():
    """Per-body-part MPJPE: v2 vs v3 side-by-side."""
    parts = ["Body", "Feet", "Face", "Left Hand", "Right Hand", "Overall"]
    v2 = [0.31, 1.22, 2.08, 1.63, 2.32, 1.78]
    v3 = [0.30, 0.16, 1.64, 1.63, 2.32, 1.51]

    x = np.arange(len(parts))
    width = 0.32

    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.patch.set_facecolor("#FDF6F0")
    ax.set_facecolor("#FDF6F0")

    bars_v2 = ax.bar(x - width / 2, v2, width, color="#F05A28", edgecolor="none", zorder=3, label="v2 (15 ep)")
    bars_v3 = ax.bar(x + width / 2, v3, width, color="#C41E3A", edgecolor="none", zorder=3, label="v3 (8 ep)")

    for bar, val in zip(bars_v2, v2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.04,
            f"{val:.2f}",
            ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color="#F05A28",
        )
    for bar, val, v2_val in zip(bars_v3, v3, v2):
        pct = (v2_val - val) / v2_val * 100 if v2_val != val else 0
        label = f"{val:.2f}"
        if pct > 0:
            label += f"\n-{pct:.0f}%"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.04,
            label,
            ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color="#C41E3A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(parts, fontsize=10)
    ax.set_ylabel("MPJPE (normalized units)", fontsize=12)
    ax.set_title("Per-Body-Part Prediction Error — v2 vs v3", fontsize=16, fontweight="bold", pad=15)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("output/mpjpe_bodyparts.png", dpi=150, bbox_inches="tight")
    print("Saved to output/mpjpe_bodyparts.png")
    plt.close()


if __name__ == "__main__":
    model_comparison_chart()
    training_comparison_chart()
    bodypart_chart()
