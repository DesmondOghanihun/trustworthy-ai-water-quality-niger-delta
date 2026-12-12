"""
Merge field data with satellite bands, filter glint, compute indices.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src.config import RAW_DATA_DIR, PROCESSED_DIR

BAND_COLS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
REFLECTANCE_MAX = 1.0


def compute_indices(df: pd.DataFrame) -> pd.DataFrame:
    print("\nComputing spectral indices...")
    df["NDVI"] = (df["B08"] - df["B04"]) / (df["B08"] + df["B04"] + 1e-10)
    df["NDWI"] = (df["B03"] - df["B08"]) / (df["B03"] + df["B08"] + 1e-10)
    df["MNDWI"] = (df["B03"] - df["B11"]) / (df["B03"] + df["B11"] + 1e-10)
    df["B2_B3_ratio"] = df["B02"] / (df["B03"] + 1e-10)
    df["B3_B4_ratio"] = df["B03"] / (df["B04"] + 1e-10)
    df["B4_B8_ratio"] = df["B04"] / (df["B08"] + 1e-10)
    print("  ✅ Computed NDVI, NDWI, MNDWI, 3 band ratios")
    return df


def main():
    print("=" * 60)
    print("MERGING FIELD DATA WITH SATELLITE VALUES")
    print("=" * 60)

    field_df = pd.read_csv(RAW_DATA_DIR / "water_quality_data.csv")
    print(f"\nField samples: {len(field_df)}")

    band_csv = PROCESSED_DIR / "satellite_band_values.csv"
    if not band_csv.exists():
        raise SystemExit(f"Missing {band_csv}. Run 02_extract_band_values.py.")

    band_df = pd.read_csv(band_csv)
    if len(band_df) == 0:
        raise SystemExit("satellite_band_values.csv is empty.")
    print(f"Satellite extractions: {len(band_df)}")

    merged = field_df.merge(band_df, on="sample_id", how="inner")
    print(f"\nAfter merge: {len(merged)} rows, {len(merged.columns)} cols")

    before = len(merged)
    merged = merged.dropna(subset=BAND_COLS)
    if before - len(merged) > 0:
        print(f"Dropped {before - len(merged)} rows with missing bands")

    before_glint = len(merged)
    glint_mask = (merged[BAND_COLS] <= REFLECTANCE_MAX).all(axis=1)
    merged = merged[glint_mask]
    print(f"\nGlint filter (reflectance > {REFLECTANCE_MAX}):")
    print(f"  Dropped: {before_glint - len(merged)}")
    print(f"  Remaining: {len(merged)}")

    if len(merged) == 0:
        raise SystemExit("ERROR: No samples left after filtering.")

    merged = compute_indices(merged)

    merged["date"] = pd.to_datetime(merged["date"])
    merged["month"] = merged["date"].dt.month
    merged["day_of_year"] = merged["date"].dt.dayofyear

    output_path = PROCESSED_DIR / "combined_with_real_satellite.csv"
    merged.to_csv(output_path, index=False)
    print(f"\n💾 Saved -> {output_path}")

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Total samples: {len(merged)}")
    print(f"\nReflectance ranges:")
    for band in BAND_COLS:
        print(f"  {band}: {merged[band].min():.4f} to {merged[band].max():.4f}")

    print(f"\nSpectral indices:")
    for idx in ["NDVI", "NDWI", "MNDWI"]:
        print(f"  {idx}: {merged[idx].min():.4f} to {merged[idx].max():.4f}")


if __name__ == "__main__":
    main()