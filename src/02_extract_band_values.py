"""
Extract Sentinel-2 reflectance at field sample coordinates.
Reprojects EPSG:4326 -> EPSG:32631 before pixel lookup.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import glob
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pyproj import Transformer

from src.config import RAW_DATA_DIR, SATELLITE_RAW_DIR, PROCESSED_DIR, S2_BANDS


TO_UTM31N = Transformer.from_crs("EPSG:4326", "EPSG:32631", always_xy=True)


def find_band_file(safe_folder: Path, band_name: str):
    patterns = [
        f"**/IMG_DATA/R10m/*_{band_name}_10m.jp2",
        f"**/IMG_DATA/R20m/*_{band_name}_20m.jp2",
        f"**/IMG_DATA/R60m/*_{band_name}_60m.jp2",
        f"**/IMG_DATA/*_{band_name}.jp2",
    ]
    for pattern in patterns:
        matches = list(safe_folder.glob(pattern))
        if matches:
            return matches[0]
    return None


def extract_value(band_path, lat: float, lon: float) -> float:
    if band_path is None:
        return np.nan
    try:
        x_proj, y_proj = TO_UTM31N.transform(lon, lat)
        with rasterio.open(band_path) as src:
            row, col = src.index(x_proj, y_proj)
            if row < 0 or row >= src.height or col < 0 or col >= src.width:
                return np.nan
            window = Window(col, row, 1, 1)
            arr = src.read(1, window=window)
            if arr.size == 0:
                return np.nan
            dn = float(arr[0, 0])
            if dn <= 0:
                return np.nan
            return dn / 10000.0
    except Exception as exc:
        print(f"    Read error on {band_path.name}: {exc}")
        return np.nan


def parse_scene_dates(safe_folders):
    parsed = []
    for folder in safe_folders:
        name = Path(folder).name
        try:
            date_str = name.split("_")[2][:8]
            parsed.append((Path(folder), datetime.strptime(date_str, "%Y%m%d")))
        except (IndexError, ValueError):
            print(f"  Skipping unparsable folder: {name}")
    return parsed


def extract_all_bands(field_df: pd.DataFrame, safe_folders):
    print("=" * 60)
    print("EXTRACTING SENTINEL-2 BAND VALUES")
    print("=" * 60)

    scenes = parse_scene_dates(safe_folders)
    print(f"\nUsable scenes: {len(scenes)}")
    if not scenes:
        return pd.DataFrame()

    rows = []
    total = len(field_df)

    for i, (_, sample) in enumerate(field_df.iterrows(), 1):
        sample_id = sample["sample_id"]
        sample_date = pd.to_datetime(sample["date"])
        lat = float(sample["latitude"])
        lon = float(sample["longitude"])

        nearest_folder, nearest_date = min(
            scenes, key=lambda x: abs((x[1] - sample_date).days)
        )
        days_diff = abs((nearest_date - sample_date).days)

        if days_diff > 30:
            print(f"  [{i}/{total}] {sample_id}: scene {days_diff}d away, SKIP")
            continue

        band_values = {
            band: extract_value(find_band_file(nearest_folder, band), lat, lon)
            for band in S2_BANDS
        }

        if all(np.isnan(v) for v in band_values.values()):
            print(f"  [{i}/{total}] {sample_id}: all bands NoData, SKIP")
            continue

        n_ok = sum(1 for v in band_values.values() if not np.isnan(v))
        print(f"  [{i}/{total}] {sample_id}: {n_ok}/{len(S2_BANDS)} OK "
              f"({days_diff}d away)")

        row = {
            "sample_id": sample_id,
            "nearest_scene_date": nearest_date.strftime("%Y-%m-%d"),
            "days_from_field_date": days_diff,
            "scene_folder": nearest_folder.name,
        }
        row.update(band_values)
        rows.append(row)

    result_df = pd.DataFrame(rows)
    output_path = PROCESSED_DIR / "satellite_band_values.csv"
    result_df.to_csv(output_path, index=False)
    print(f"\n✅ Extracted {len(result_df)} samples -> {output_path}")
    return result_df


if __name__ == "__main__":
    field_csv = RAW_DATA_DIR / "water_quality_data.csv"
    if not field_csv.exists():
        raise SystemExit(f"Missing field data: {field_csv}")

    field_df = pd.read_csv(field_csv)
    print(f"Loaded {len(field_df)} field samples")

    safe_folders = glob.glob(str(SATELLITE_RAW_DIR / "*.SAFE"))
    if not safe_folders:
        raise SystemExit(f"No .SAFE folders in {SATELLITE_RAW_DIR}.")

    print(f"Found {len(safe_folders)} .SAFE products")
    extract_all_bands(field_df, safe_folders)