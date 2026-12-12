"""
Figure 3: Observed vs predicted scatter for the four best-performing targets.
Reads model_performance_real.csv and the saved test set, refits nothing —
uses the predictions regenerated from the persisted test set.

Run from project root:
    python src\07_figure3_observed_vs_predicted.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import r2_score

from src.config import PROCESSED_DIR, MODELS_DIR, FIGURES_DIR


# Which target uses which model (matches Table 3 best-model column)
TARGET_MODELS = [
    ("conductivity", "rf"),
    ("BOD", "rf"),
    ("DO", "rf"),
    ("pH", "xgb"),
]

# Axis label units
UNITS = {
    "conductivity": "Conductivity (µS/cm)",
    "BOD": "BOD (mg/L)",
    "DO": "DO (mg/L)",
    "pH": "pH",
}


def main():
    # Load persisted test set
    X_test = pd.read_csv(PROCESSED_DIR / "X_test_real.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test_real.csv")

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.0))
    axes = axes.flatten()

    for ax, (target, model_type) in zip(axes, TARGET_MODELS):
        model_path = MODELS_DIR / f"{target}_{model_type}_real.pkl"
        if not model_path.exists():
            ax.text(0.5, 0.5, f"Missing model:\n{model_path.name}",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=10, color="red")
            ax.axis("off")
            continue

        model = joblib.load(model_path)
        y_true = y_test[target].values
        y_pred = model.predict(X_test)

        # Metrics
        r2 = r2_score(y_true, y_pred)
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        # Scatter
        ax.scatter(y_true, y_pred, s=60, alpha=0.75,
                   edgecolors="black", linewidths=0.8,
                   color="#2980B9", zorder=3)

        # 1:1 line
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        pad = (hi - lo) * 0.05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                linestyle="--", color="black", linewidth=1.2,
                label="1:1 line", zorder=2)

        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"Observed {UNITS[target]}", fontsize=11)
        ax.set_ylabel(f"Predicted {UNITS[target]}", fontsize=11)
        ax.set_title(f"({chr(97 + TARGET_MODELS.index((target, model_type)))}) "
                     f"{target.capitalize()}",
                     fontsize=12, fontweight="bold", loc="left")

        # Stats box
        ax.text(0.05, 0.95,
                f"R² = {r2:.3f}\nRMSE = {rmse:.3f}",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=10, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#888888", linewidth=0.8))

        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=9, frameon=True)

    plt.tight_layout()
    out = FIGURES_DIR / "Fig3.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Saved -> {out}")


if __name__ == "__main__":
    main()