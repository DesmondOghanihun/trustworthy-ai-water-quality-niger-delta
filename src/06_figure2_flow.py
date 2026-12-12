"""
Figure 2: Sample retention flow diagram.
Shows 222 field samples -> 66 matched -> 62 final.

Run from project root:
    python src\06_figure2_flow.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from src.config import FIGURES_DIR


# ---------- Content ----------
STAGES = [
    {
        "title": "Field samples",
        "detail": "222 samples collected\nJan 2025 – Feb 2026",
        "colour": "#2C3E50",
    },
    {
        "title": "Satellite matching",
        "detail": "Nearest cloud-free Sentinel-2\nscene within 30 days",
        "colour": "#2980B9",
    },
    {
        "title": "Valid reflectance",
        "detail": "66 samples with 10/10\nbands extracted",
        "colour": "#27AE60",
    },
    {
        "title": "Glint filter",
        "detail": "Reflectance > 1.0 in any band\nremoved (n = 4)",
        "colour": "#E67E22",
    },
    {
        "title": "Final dataset",
        "detail": "62 samples\nfor analysis",
        "colour": "#C0392B",
    },
]


def draw_box(ax, x, y, w, h, title, detail, colour):
    """Draw a rounded box with title and detail text."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=2.0, edgecolor=colour, facecolor="white",
        zorder=2,
    )
    ax.add_patch(box)

    # Title (bold, coloured)
    ax.text(
        x, y + h * 0.18, title,
        ha="center", va="center", fontsize=13, fontweight="bold",
        color=colour, zorder=3,
    )
    # Detail (smaller, dark grey)
    ax.text(
        x, y - h * 0.18, detail,
        ha="center", va="center", fontsize=10,
        color="#222222", zorder=3, linespacing=1.3,
    )


def draw_arrow(ax, x0, y0, x1, y1, label=None):
    """Draw a downward arrow with optional side label."""
    arrow = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=20,
        linewidth=1.8, color="#555555", zorder=1,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (x0 + x1) / 2 + 0.05, (y0 + y1) / 2, label,
            ha="left", va="center", fontsize=9, style="italic",
            color="#555555",
        )


def main():
    fig, ax = plt.subplots(figsize=(6.7, 9.0))   # 170 mm wide
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Vertical positions (top to bottom)
    positions = [0.90, 0.72, 0.54, 0.36, 0.14]
    box_w, box_h = 0.72, 0.13

    # Side labels for exclusions
    side_labels = [
        None,
        "156 excluded (temporal\nmismatch or NoData)",
        None,
        "4 excluded (glint\ncontamination)",
        None,
    ]

    for i, (pos, stage, side) in enumerate(zip(positions, STAGES, side_labels)):
        draw_box(ax, 0.5, pos, box_w, box_h,
                 stage["title"], stage["detail"], stage["colour"])

        if side:
            ax.text(0.92, pos, side,
                    ha="left", va="center", fontsize=9,
                    color="#7F8C8D", style="italic", linespacing=1.3)

        if i < len(positions) - 1:
            draw_arrow(ax, 0.5, pos - box_h / 2 - 0.005,
                       0.5, positions[i + 1] + box_h / 2 + 0.005)

    plt.tight_layout()
    out = FIGURES_DIR / "Fig2.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Saved -> {out}")


if __name__ == "__main__":
    main()