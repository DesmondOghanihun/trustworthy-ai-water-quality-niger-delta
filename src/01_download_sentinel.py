"""
Download Sentinel-2 L2A imagery via CDSE OAuth.
If OAuth fails, download manually via Copernicus Browser.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cdse import CDSEClient
from src.config import (
    CDSE_CLIENT_ID, CDSE_CLIENT_SECRET,
    STUDY_BBOX, SATELLITE_START_DATE, SATELLITE_END_DATE,
    MAX_CLOUD_COVER, SATELLITE_RAW_DIR,
)


def download_sentinel_products():
    print("=" * 60)
    print("DOWNLOADING SENTINEL-2 L2A IMAGERY")
    print("=" * 60)

    if not CDSE_CLIENT_ID or not CDSE_CLIENT_SECRET:
        raise SystemExit(
            "Missing CDSE credentials. Create .env with CDSE_CLIENT_ID "
            "and CDSE_CLIENT_SECRET, or download manually."
        )

    client = CDSEClient(client_id=CDSE_CLIENT_ID,
                        client_secret=CDSE_CLIENT_SECRET)

    print(f"\nBBox: {STUDY_BBOX}")
    print(f"Dates: {SATELLITE_START_DATE} to {SATELLITE_END_DATE}")

    products = client.search(
        bbox=STUDY_BBOX,
        start_date=SATELLITE_START_DATE,
        end_date=SATELLITE_END_DATE,
        collection="sentinel-2-l2a",
        cloud_cover_max=MAX_CLOUD_COVER,
        limit=50,
    )

    print(f"\nFound {len(products)} products")
    if not products:
        return []

    for i, p in enumerate(products, 1):
        props = getattr(p, "properties", {}) or {}
        print(f"  {i}. {p.name}")
        print(f"     Date: {props.get('datetime', 'N/A')}")
        print(f"     Cloud: {props.get('eo:cloud_cover', 'N/A')}%")

    downloaded = client.download_all(
        products,
        output_dir=str(SATELLITE_RAW_DIR),
        parallel=True, max_workers=3,
    )
    print(f"\n✅ Downloaded {len(downloaded)} products")
    return downloaded


if __name__ == "__main__":
    download_sentinel_products()