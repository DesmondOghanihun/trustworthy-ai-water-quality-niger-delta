"""
Train Random Forest and XGBoost models with real satellite features.
Compare full models (satellite + in-situ) against satellite-only models.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.config import PROCESSED_DIR, MODELS_DIR, REPORTS_DIR


SATELLITE_FEATURES = [
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
    "NDVI", "NDWI", "MNDWI",
    "B2_B3_ratio", "B3_B4_ratio", "B4_B8_ratio",
]

INSITU_AUX = [
    "water_temperature", "COD", "TDS", "nitrate", "phosphate", "lead", "iron",
]

TARGETS = ["pH", "DO", "BOD", "conductivity", "salinity"]


def build_matrix(df):
    """Full feature matrix: satellite + in-situ auxiliaries."""
    feats = [c for c in SATELLITE_FEATURES + INSITU_AUX if c in df.columns]
    tgts = [t for t in TARGETS if t in df.columns]

    X = df[feats].apply(pd.to_numeric, errors="coerce")
    y = df[tgts].apply(pd.to_numeric, errors="coerce")

    X = X.fillna(X.median())
    y = y.fillna(y.median())

    return X, y, feats, tgts


def fit_model(model_type, Xtr, Xte, ytr, yte, target):
    """Train one full-feature model."""
    if model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_split=5,
            random_state=42, n_jobs=-1,
        )
    else:
        model = XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            random_state=42, n_jobs=-1,
        )

    model.fit(Xtr, ytr[target])
    pred = model.predict(Xte)

    return model, pred, {
        "target": target,
        "model": model_type,
        "features": "all",
        "test_r2": r2_score(yte[target], pred),
        "test_rmse": float(np.sqrt(mean_squared_error(yte[target], pred))),
        "test_mae": mean_absolute_error(yte[target], pred),
    }


def train_satellite_only(df, target_name):
    """
    Train using ONLY satellite features for a given target.
    Isolates the remote sensing contribution.
    """
    sat_cols = [c for c in SATELLITE_FEATURES if c in df.columns]
    X = df[sat_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target_name], errors="coerce")

    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    if len(X) < 20:
        print(f"  {target_name}: too few samples ({len(X)}), skipping")
        return None

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_split=5,
        random_state=42, n_jobs=-1,
    )
    model.fit(Xtr_s, ytr)
    pred = model.predict(Xte_s)

    r2 = r2_score(yte, pred)
    rmse = float(np.sqrt(mean_squared_error(yte, pred)))
    mae = mean_absolute_error(yte, pred)

    print(f"  {target_name}: R²={r2:.4f} RMSE={rmse:.4f} "
          f"(train={len(Xtr)}, test={len(Xte)})")

    # Save
    joblib.dump(model, MODELS_DIR / f"{target_name}_satellite_only_rf.pkl")
    joblib.dump(scaler, MODELS_DIR / f"{target_name}_satellite_only_scaler.pkl")

    return {
        "target": target_name,
        "model": "rf",
        "features": "satellite_only",
        "test_r2": r2,
        "test_rmse": rmse,
        "test_mae": mae,
    }


def main():
    print("=" * 60)
    print("TRAINING MODELS WITH REAL SATELLITE FEATURES")
    print("=" * 60)

    data_path = PROCESSED_DIR / "combined_with_real_satellite.csv"
    if not data_path.exists():
        raise SystemExit(f"Missing {data_path}. Run 03_merge_and_clean.py.")

    df = pd.read_csv(data_path)
    print(f"\nLoaded {len(df)} samples")

    X, y, feats, tgts = build_matrix(df)
    print(f"Features: {len(feats)}")
    print(f"Targets: {tgts}")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain: {len(Xtr)} | Test: {len(Xte)}")

    scaler = StandardScaler()
    Xtr_s = pd.DataFrame(scaler.fit_transform(Xtr),
                        columns=Xtr.columns, index=Xtr.index)
    Xte_s = pd.DataFrame(scaler.transform(Xte),
                        columns=Xte.columns, index=Xte.index)

    # ---------- Full models (all features) ----------
    print("\n" + "=" * 60)
    print("FULL MODELS (satellite + in-situ auxiliaries)")
    print("=" * 60)

    results = []
    best_models = {}

    for target in tgts:
        print(f"\nTarget: {target}")
        print("-" * 40)

        for model_type in ("rf", "xgb"):
            model, _, metrics = fit_model(
                model_type, Xtr_s, Xte_s, ytr, yte, target
            )
            results.append(metrics)
            best_models[f"{target}_{model_type}"] = model

            print(f"  {model_type.upper()}: R²={metrics['test_r2']:.4f} "
                  f"RMSE={metrics['test_rmse']:.4f} "
                  f"MAE={metrics['test_mae']:.4f}")

    # ---------- Satellite-only models ----------
    print("\n" + "=" * 60)
    print("SATELLITE-ONLY MODELS (remote sensing contribution)")
    print("=" * 60)

    for target in tgts:
        sat_metrics = train_satellite_only(df, target)
        if sat_metrics is not None:
            results.append(sat_metrics)

    # ---------- Summary ----------
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # Save
    joblib.dump(scaler, MODELS_DIR / "scaler_real.pkl")
    for name, model in best_models.items():
        joblib.dump(model, MODELS_DIR / f"{name}_real.pkl")

    results_df.to_csv(REPORTS_DIR / "model_performance_real.csv", index=False)
    Xte_s.to_csv(PROCESSED_DIR / "X_test_real.csv", index=False)
    yte.to_csv(PROCESSED_DIR / "y_test_real.csv", index=False)

    print(f"\n💾 Models -> {MODELS_DIR}")
    print(f"💾 Results -> {REPORTS_DIR / 'model_performance_real.csv'}")

    # Interpretive summary
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    for _, row in results_df.iterrows():
        if row["features"] == "satellite_only":
            verdict = ("usable" if row["test_r2"] > 0.3
                       else "not retrievable from satellite alone")
            print(f"  {row['target']:<15} satellite-only R²={row['test_r2']:.3f} -> {verdict}")


if __name__ == "__main__":
    main()