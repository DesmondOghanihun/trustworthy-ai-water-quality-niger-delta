"""
Central configuration for the water quality project.
"""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
SATELLITE_RAW_DIR = BASE_DIR / "data" / "satellite" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

for d in [RAW_DATA_DIR, SATELLITE_RAW_DIR, PROCESSED_DIR,
          FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CDSE_CLIENT_ID = os.getenv("CDSE_CLIENT_ID")
CDSE_CLIENT_SECRET = os.getenv("CDSE_CLIENT_SECRET")

STUDY_BBOX = [5.35, 5.35, 5.95, 5.75]
SATELLITE_START_DATE = "2025-01-01"
SATELLITE_END_DATE = "2026-02-28"
MAX_CLOUD_COVER = 30

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]