"""
Figure 4: Full-model vs satellite-only R² comparison across all five targets.
Reads outputs/reports/model_performance_real.csv.

Run from project root:
    python src\08_figure4_r2_comparison.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import REPORTS_DIR, FIGURES_DIR


TARGET_ORDER = ["conductivity", "BOD", "DO", "pH", "salinity"]
COLOUR_FULL = "#2980B9"
COLOUR_SAT = "#E74C3C"


def main():
    csv_path = REPORTS_DIR / "model_performance_real.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}. Run 04_train_models.py first.")

    df = pd.read_csv(csv_path)

    # For each target, take the best "all" R² and the "satellite_only" R²
    rows = []
    for target in TARGET_ORDER:
        sub = df[df["target"] == target]
        full = sub[sub["features"] == "all"]
        sat = sub[sub["features"] == "satellite_only"]

        if full.empty or sat.empty:
            print(f"⚠️ Skipping {target}: missing rows")
            continue

        rows.append({
            "target": target,
            "full_r2": float(full["test_r2"].max()),
            "sat_r2": float(sat["test_r2"].iloc[0]),
        })

    plot_df = pd.DataFrame(rows)

    # Plot
    x = np.arange(len(plot_df))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    bars_full = ax.bar(x - width / 2, plot_df["full_r2"], width,
                       label="Full model (satellite + in-situ)",
                       color=COLOUR_FULL, edgecolor="black", linewidth=0.8)
    bars_sat = ax.bar(x + width / 2, plot_df["sat_r2"], width,
                      label="Satellite-only",
                      color=COLOUR_SAT, edgecolor="black", linewidth=0.8)

    # Zero line
    ax.axhline(0, color="black", linewidth=1.0)

    # Annotate R² values
    for bar in list(bars_full) + list(bars_sat):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 0.02 if h >= 0 else -0.02
        ax.text(bar.get_x() + bar.get_width() / 2,
                h + offset, f"{h:.2f}",
                ha="center", va=va, fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([t.capitalize() for t in plot_df["target"]],
                       fontsize=11, fontweight="bold")
    ax.set_ylabel("Test-set R²", fontsize=12)
    ax.set_title("Full vs satellite-only predictive performance",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(-0.85, 1.15)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=10, frameon=True)

    # Subtle note under the axis
    fig.text(0.5, -0.02,
             "Satellite-only R² at or below zero indicates no usable predictive "
             "signal from Sentinel-2 reflectance alone.",
             ha="center", fontsize=9, style="italic", color="#555555")

    plt.tight_layout()
    out = FIGURES_DIR / "Fig4.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Saved -> {out}")


if __name__ == "__main__":
    main()