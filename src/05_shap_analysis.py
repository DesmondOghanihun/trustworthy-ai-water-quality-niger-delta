"""
SHAP analysis for the BOD model (or any target).
Change TARGET and MODEL_TYPE to analyze different models.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib

from src.config import PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR


TARGET = "BOD"
MODEL_TYPE = "rf"


def main():
    print("=" * 60)
    print(f"SHAP ANALYSIS: {TARGET} ({MODEL_TYPE.upper()})")
    print("=" * 60)

    x_test_path = PROCESSED_DIR / "X_test_real.csv"
    if not x_test_path.exists():
        raise SystemExit(f"Missing {x_test_path}. Run 04_train_models.py.")

    X_test = pd.read_csv(x_test_path)
    feature_names = X_test.columns.tolist()
    print(f"\nTest samples: {len(X_test)} | Features: {len(feature_names)}")

    model_path = MODELS_DIR / f"{TARGET}_{MODEL_TYPE}_real.pkl"
    if not model_path.exists():
        raise SystemExit(f"Missing {model_path}. Run 04_train_models.py.")

    model = joblib.load(model_path)
    print(f"Model: {model_path.name}")

    print("\nComputing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # 1. Summary plot
    summary_path = FIGURES_DIR / f"shap_summary_real_{TARGET}.png"
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test,
                      feature_names=feature_names,
                      show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ {summary_path}")

    # 2. Bar importance
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": mean_abs,
    }).sort_values("importance", ascending=True)

    bar_path = FIGURES_DIR / f"shap_importance_real_{TARGET}.png"
    plt.figure(figsize=(10, 8))
    plt.barh(importance_df["feature"][-15:],
             importance_df["importance"][-15:])
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"Feature importance: {TARGET}")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ {bar_path}")

    # 3. Top 10
    print(f"\nTop 10 features for {TARGET}:")
    print("-" * 55)
    for _, row in importance_df.tail(10).iloc[::-1].iterrows():
        print(f"  {row['feature']:<20} {row['importance']:.4f}")

    # 4. Save CSV
    csv_path = REPORTS_DIR / f"shap_importance_real_{TARGET}.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"\n💾 {csv_path}")

    # 5. Dependence plots
    print("\nDependence plots...")
    top_features = importance_df.tail(3)["feature"].tolist()[::-1]
    for feature in top_features:
        try:
            idx = feature_names.index(feature)
            dep_path = FIGURES_DIR / f"shap_dependence_{TARGET}_{feature}.png"
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(
                idx, shap_values, X_test,
                feature_names=feature_names, show=False,
            )
            plt.tight_layout()
            plt.savefig(dep_path, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"  ✅ {feature}")
        except Exception as exc:
            print(f"  ⚠️ {feature}: {exc}")

    print("\n✅ SHAP analysis complete")


if __name__ == "__main__":
    main()