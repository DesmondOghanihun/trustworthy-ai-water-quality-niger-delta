# Trustworthy AI for Water Quality and Pollution-Risk Assessment
## An Empirical Test of Sentinel-2 Retrieval Limits in a Tropical Estuary

Reproducibility package for the manuscript submitted to *BMC Environmental Science*.

### What this repository contains

| Folder | Contents |
|---|---|
| `src/` | Python scripts for satellite download, band extraction, model training, SHAP analysis, and figure generation |
| `data/raw/` | In-situ water quality measurements (222 samples, Jan 2025–Feb 2026) |
| `data/processed/` | Merged dataset with real Sentinel-2 reflectance for 62 samples |
| `outputs/models/` | Trained Random Forest and XGBoost models (full and satellite-only variants) |
| `outputs/reports/` | Model performance metrics and SHAP importance tables |
| `outputs/figures/` | Figures 1–5 and Supplementary Figures 1–2 as submitted |

### Key findings

- Full models (satellite + in-situ): conductivity R² = 0.974, BOD R² = 0.937, DO R² = 0.898
- Satellite-only models: R² ≤ 0 for all targets (pH −0.601, DO −0.625, BOD −0.201, conductivity −0.184, salinity 0.035)
- SHAP: best satellite feature (B06) contributes 18× less than iron to BOD prediction

### Reproduction

```bash
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Download Sentinel-2 scenes manually from Copernicus Browser
#    See src/01_download_sentinel.py for scene identifiers
#    Place extracted .SAFE folders in data/satellite/raw/

# 3. Run the pipeline in order
python src/02_extract_band_values.py
python src/03_merge_and_clean.py
python src/04_train_models.py
python src/05_shap_analysis.py

# 4. Generate figures
python src/06_figure2_flow.py
python src/07_figure3_observed_vs_predicted.py
python src/08_figure4_r2_comparison.py
