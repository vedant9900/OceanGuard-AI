# OceanGuard AI

**Detect. Trace. Protect.**

Local maritime surveillance research prototype for SAR (Synthetic Aperture Radar) oil-spill detection, georeferenced footprint estimation, incident management, and heuristic AIS vessel screening.

> **Demo Video:** Watch **[oceanguard_demo.mp4](oceanguard_demo.mp4)** (`1440×900` MP4) for an end-to-end walkthrough of patch classification, full-scene U-Net/ensemble detection, ground-truth comparison, GeoTIFF upload, AIS screening, drift backtracking, and printable reports.

---

## Key Capabilities

* **Manual 256×256 Patch Analysis (`POST /analyze`)**
  * Extracts 9 physical SAR texture features (`mean`, `std`, `min`, `max`, `skew`, `kurtosis`, `edge_density`, `glcm_contrast`, `glcm_homogeneity`) and scores with a Random Forest classifier (`oil_spill_detector.pkl`).
  * Supports interactive heatmap overlays (`GET /images/{name}/segment`) and simulated AIS suspects exclusively on `synthetic_demo.tif`.
* **Full-Scene Segmentation & Ensemble Detection (`GET /images/{name}/scan`)**
  * Supports six detection modes:
    * `ensemble` — Validation-tuned fusion of Original U-Net, Expanded U-Net, and continuous local-contrast-refined RF (`refine_scores`) with connected-component filtering (`ensemble.py`, `refinement.py`).
    * `unet` — Scene-held-out U-Net (`unet.pt`).
    * `expanded` — INPE-pretrained & Gulf-of-Mexico fine-tuned U-Net (`unet_expanded.pt`).
    * `inpe` — Direct INPE-pretrained U-Net (`unet_inpe_pretrained.pt`).
    * `refined` — Multi-scale local-contrast refined Random Forest (`refinement.py`).
    * `baseline` — Sliding-window Original Random Forest (`scan_scene`).
  * Optional horizontal-flip test-time augmentation (`tta=true`) and automatic checkpoint/validation threshold loading (`tuned=true`) with slider override.
* **Geospatial Footprint & Web Mercator Overlay (`geospatial.py`)**
  * Computes predicted oil area ($\text{km}^2$) and scanned area using projected CRS grid units or ellipsoidal row areas for geographic CRS.
  * Generates a Web Mercator (`EPSG:3857`) prediction overlay rendered directly on the dashboard's aspect-corrected (`cos(lat)`) coordinate plot, plus an OpenStreetMap link for real georeferenced scenes.
  * Ground-truth comparison (`TP`, `FP`, `FN`, `TN`, Accuracy, Precision, Recall, F1, IoU) whenever a matching mask exists in `train/masks/`.
* **Incident Register & Heuristic AIS Vessel Screening (`incidents.py`, `ais_archive.py`)**
  * Local SQLite (`WAL` mode) incident register (`POST /incidents`, `GET /incidents`, `PATCH /incidents/{key}`, `DELETE /incidents/{key}`) with image separation (`incident_images` table) for fast listing.
  * Supports both uploaded AIS CSVs and local NOAA / MarineCadastre daily `AIS_YYYY_MM_DD.zip`/`.csv` archives in `ais_archive/`.
  * Unified vessel scoring combining proximity (`distance_km`), `COG`/heading alignment (`bearing_score`), multi-ping & ongoing AIS silence (`gap_score`, `max_gap_hours`), and optional wind/current drift backtracking (`drift_backtrack_latlon`).
  * Area-based review priority (`Routine` < 1 km², `Elevated` 1–10 km², `High` ≥ 10 km²) and vessel escalation tier (`LOG ONLY`, `HUMAN REVIEW`, `AUTO-ESCALATE`).
* **Upload Management & Reporting (`static/index.html`)**
  * Drag-and-drop GeoTIFF uploads (`POST /upload`, `DELETE /images/{name}`, max 150 MB / 30M pixels, single-band calibrated SAR dB).
  * Exportable JSON results and printable HTML/PDF analysis reports.

---

## Saved Exploratory Test-Set Benchmark (`comparison_results.json` & `ensemble_results.json`)

Macro averages across the 3 held-out Gulf of Mexico test scenes (`20190908.tif`, `20200331.tif`, `20190816.tif`):

| Model | Macro Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ensemble** (U-Net + Expanded U-Net + Refined RF) | 98.51% | 38.86% | 75.15% | **45.69%** | **32.46%** |
| **Original U-Net** (`unet.pt`) | 98.42% | 38.76% | 72.94% | 44.35% | 31.02% |
| **Expanded U-Net** (`unet_expanded.pt`) | 98.27% | 36.21% | 75.86% | 43.08% | 30.21% |
| **Refined RF** (`refinement.py`) | 98.56% | 30.86% | 61.33% | 39.38% | 26.35% |
| **INPE Direct** (`unet_inpe_pretrained.pt`) | 99.27% | 48.51% | 5.12% | 8.91% | 5.11% |
| **Original RF Baseline** (`oil_spill_detector.pkl`) | 34.83% | 1.13% | 100.00% | 2.24% | 1.13% |

> **Note:** These are exploratory benchmarks on the 14-scene Ramirez / Trujillo-Acatitla Sentinel-1 dataset ([Zenodo 4672426](https://zenodo.org/records/4672426), CC BY 4.0). Existing Random Forest training patches may overlap test scenes.

---

## Quick Start (Windows)

1. Install **Python 3.11** (including the Windows `py` launcher).
2. Double-click `start_windows.bat` (creates `.venv`, installs `requirements.txt`, and launches Uvicorn).
3. Open **http://127.0.0.1:8000** in your browser.

Or run manually from the project directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### Docker

```bash
docker build -t oceanguard .
docker run --rm -p 127.0.0.1:8000:8000 oceanguard
```

To use real imagery inside Docker, mount your `train/` folder at `/app/train`.

---

## Datasets & AIS Format

* **Synthetic Demo:** `synthetic_demo.tif` is auto-generated on startup so the UI and patch/scan pipelines work without external downloads.
* **Real SAR Imagery:** Download `Radar_data.rar` from [Zenodo Record 4672426](https://zenodo.org/records/4672426) and extract images/masks into `train/images/` and `train/masks/`.
* **AIS CSV Import:**
  * Patch analysis: `vessel_id,lat,lon,heading_deg,last_ping_before_gap,first_ping_after_gap`
  * Full-scene incident screening: `vessel_id,lat,lon,timestamp` (optional: `heading_deg`/`cog`, `sog`, `vessel_name`)
  * Timestamps must include timezone (e.g., `2020-01-01T14:00:00Z`).
* **NOAA / MarineCadastre Archive:** Place daily `AIS_YYYY_MM_DD.zip` or `.csv` files in `ais_archive/`.

---

## Testing

```bash
python -m unittest discover -v
```

All **27 unit tests** (`test_app.py`, `test_scene_scan.py`, `test_geospatial.py`, `test_ais_archive.py`) pass in the local `.venv` (`Python 3.11`, `scikit-learn==1.6.1`, `torch==2.15.0+cpu`, `httpx2==2.18.1`).

---

## Project Structure

* `app.py` — FastAPI backend, image validation, caching, scan & incident APIs
* `static/index.html` — Single-page dark-mode surveillance dashboard
* `oil_spill_pipeline.py` — Feature extraction, geolocation, vessel scoring, drift backtracking
* `refinement.py` — Multi-scale SAR local-contrast scoring & mask cleanup
* `ensemble.py` — Validation-tuned U-Net + RF score fusion
* `train_compare.py`, `train_expanded.py` — U-Net training & cross-dataset pretraining scripts
* `geospatial.py` — Projected/ellipsoidal area estimation & Web Mercator overlay generation
* `incidents.py`, `ais_archive.py` — SQLite incident register & MarineCadastre AIS screening
* `evaluate.py` — Validation-patch evaluation (`metrics.json`)
* `oceanguard_demo.mp4` — Full feature walkthrough video

---

## Limitations & Responsible Use

* Research prototype only — model predictions are uncalibrated investigative indicators, **not** confirmed oil spills.
* AIS vessel scores and review priorities are heuristic leads, **not** proof of liability or environmental severity.
* Do not expose the server publicly without authentication, TLS, and resource limits; do not load untrusted `.pkl` files.
