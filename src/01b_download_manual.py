"""
Download Sentinel-2 L2A using username/password authentication.
Bypasses the OAuth audience issue.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import json
from getpass import getpass
from src.config import (
    STUDY_BBOX, SATELLITE_START_DATE, SATELLITE_END_DATE,
    MAX_CLOUD_COVER, SATELLITE_RAW_DIR
)

# CDSE OData API endpoints
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
ODATA_SEARCH_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_BASE = "https://download.dataspace.copernicus.eu/odata/v1/Products"


def get_token(username, password):
    """Get access token using password grant (client_id=cdse-public)."""
    data = {
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": username,
        "password": password,
    }
    resp = requests.post(TOKEN_URL, data=data, timeout=30)
    if resp.status_code != 200:
        raise SystemExit(f"Auth failed ({resp.status_code}): {resp.text}")
    return resp.json()["access_token"]


def search_products(token):
    """Search for Sentinel-2 L2A products."""
    west, south, east, north = STUDY_BBOX
    # OData spatial filter
    filter_str = (
        f"Collection/Name eq 'SENTINEL-2' and "
        f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' "
        f"and att/OData.CSC.StringAttribute/Value eq 'S2MSI2A') and "
        f"ContentDate/Start ge {SATELLITE_START_DATE}T00:00:00.000Z and "
        f"ContentDate/End le {SATELLITE_END_DATE}T23:59:59.000Z and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(("
        f"{west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))')"
    )

    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "$filter": filter_str,
        "$top": 50,
        "$orderby": "ContentDate/Start desc",
    }

    print(f"\nSearching...")
    resp = requests.get(ODATA_SEARCH_URL, headers=headers, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    products = data.get("value", [])
    print(f"Found {len(products)} products (before cloud filtering)")

    # Filter by cloud cover (attributes)
    filtered = []
    for p in products:
        attrs = {a["Name"]: a["Value"] for a in p.get("Attributes", [])}
        cloud = attrs.get("cloudCover", 100)
        if cloud <= MAX_CLOUD_COVER:
            filtered.append((p, cloud))
            print(f"  {p['Name']} | Cloud: {cloud}% | Date: {p['ContentDate']['Start'][:10]}")

    print(f"\nPassed cloud filter (<= {MAX_CLOUD_COVER}%): {len(filtered)}")
    return [p for p, _ in filtered]


def download_product(token, product, output_dir):
    """Download a single product as .zip and extract."""
    product_id = product["Id"]
    product_name = product["Name"]
    url = f"{DOWNLOAD_BASE}({product_id})/$value"

    headers = {"Authorization": f"Bearer {token}"}
    zip_path = output_dir / f"{product_name}.zip"

    if zip_path.exists():
        print(f"  Already exists: {zip_path.name}")
        return zip_path

    print(f"  Downloading {product_name}...")
    with requests.get(url, headers=headers, stream=True, timeout=600) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(zip_path, "wb") as f:
            downloaded = 0
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r    {pct:.1f}%", end="", flush=True)
    print()
    return zip_path


def main():
    print("=" * 60)
    print("MANUAL SENTINEL-2 DOWNLOAD (password auth)")
    print("=" * 60)

    username = input("CDSE username (email): ").strip()
    password = getpass("CDSE password: ")

    token = get_token(username, password)
    print("✅ Authenticated")

    products = search_products(token)
    if not products:
        print("No products found. Try widening dates or raising MAX_CLOUD_COVER.")
        return

    print(f"\nDownloading {len(products)} products to {SATELLITE_RAW_DIR}")
    for i, product in enumerate(products, 1):
        print(f"\n[{i}/{len(products)}] {product['Name']}")
        try:
            zip_path = download_product(token, product, SATELLITE_RAW_DIR)
            print(f"  ✅ Saved: {zip_path.name}")
        except Exception as e:
            print(f"  ❌ Failed: {e}")

    print("\nDone. Extract .zip files manually or use 02_extract_band_values.py")
    print("(Rasterio can read directly from .zip if you keep them zipped)")


if __name__ == "__main__":
    main()