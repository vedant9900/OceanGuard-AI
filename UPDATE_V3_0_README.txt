OceanGuard AI v3.0 — cumulative demo reliability update (v2.8 / v2.9 / v3.0)

Installation
1. Stop the running server and back up existing app.py, static/index.html and tests.
2. Extract this ZIP into the existing OceanGuard-AI project root; replace matching files.
   It is an update, not a standalone project. Requires the existing v2.7+ installation,
   trained checkpoints, ensemble/refinement modules and dataset.
3. Start start_windows.bat and refresh the dashboard with Ctrl+F5.
   No model training or new app runtime dependencies are required.

Changes
- Automatic detection now populates the top result panel and enables report/JSON exports.
  The panel shows the actual model, threshold, estimated predicted area or pixel count,
  predicted centroid (if georeferenced), and explicitly labeled scanned-pixel fraction.
- Manual patch analysis identifies the original Random Forest and its uncalibrated
  model score. A patch is not pixel segmentation, so its predicted oil area is unavailable.
- The slider always controls the manual Random Forest patch/heatmap. For ensemble scans,
  the actual configured threshold is displayed; check the override to use the slider.
  Other full-scene models use the slider.
- Print report / PDF opens a readable report for the current result, and the full-scene
  section also has its own print button. Reports include timestamps, scene, model,
  threshold, coordinates, footprint or unavailability, SAR images, AIS and limitations.
  The browser's print dialog can save to PDF. JSON exports remain separately available.
- Simulated vessels are generated only during positive synthetic_demo.tif patch analysis,
  and explicitly labeled as fictional. Real TIFFs without imported AIS show No AIS data
  loaded, no candidate table and no ship-based review assessment. Full-scene AIS is
  screened via the incident register. Once saved, its observations appear in the current
  scan's report. Area-only incident review priority remains separate from vessel scoring.
- Date-only filenames no longer imply a 14:00 UTC acquisition time. Input a verified
  acquisition timestamp for real AIS screening. Analysis time is recorded separately.

Verification
- python -m unittest discover -v: 22 tests passed (all recovered project Python tests).
- Python compilation and Node JavaScript syntax checks passed.
- Headless Chromium browser smoke check passed: threshold controls, actual RF scan on a
  non-demo synthetic raster fixture, top panel, missing AIS, both report layouts/images,
  synthetic patch and simulated vessel list, and print callback (dialog stubbed).
- Ensemble threshold behavior tested using deterministic fixture maps with the original
  fusion function. Actual U-Net checkpoint inference, original 14 satellite scenes,
  live historical AIS and Windows print/PDF output were not tested.
- No checkpoint, dataset, detection algorithm, saved ensemble settings or database is
  included or overwritten. No alerts are sent. Predictions are not confirmed spills;
  candidate observations are investigative leads, never proof of responsibility.
