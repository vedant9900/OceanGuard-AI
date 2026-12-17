"""Local OceanGuard dashboard. Only load the bundled trusted model."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import io
import json
import math
import os
from threading import BoundedSemaphore, Lock
from pathlib import Path
import uuid
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import rasterio
from sklearn.metrics import classification_report, confusion_matrix
import ais_archive
import incidents
from oil_spill_pipeline import (
    FEATURE_NAMES,
    _bearing_score,
    _distance_score,
    _gap_score,
    bearing_deg,
    drift_backtrack_latlon,
    escalation_tier,
    extract_patch_features,
    haversine_km,
    parse_date_from_filename,
    pixel_to_latlon,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'train' / 'images'
DATA.mkdir(parents=True, exist_ok=True)
UPLOADS = ROOT / 'uploads'
UPLOADS.mkdir(parents=True, exist_ok=True)
DEMO = 'synthetic_demo.tif'
scan_cache = OrderedDict()
scan_lock = Lock()
inference_gate = BoundedSemaphore(2)
app = FastAPI(title='OceanGuard AI')
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')


@lru_cache(maxsize=1)
def model():
    return joblib.load(ROOT / 'oil_spill_detector.pkl')


def path_for(name):
    if Path(name).name != name or not name.lower().endswith(('.tif', '.tiff')):
        raise HTTPException(400, 'Invalid TIFF name')
    for folder in (DATA, UPLOADS):
        p = folder / name
        if p.is_file() and not p.is_symlink():
            return p
    raise HTTPException(404, 'Image not found')


def read_image(p):
    with rasterio.open(p) as s:
        if s.count != 1 or s.width * s.height > 30_000_000 or min(s.width, s.height) < 256:
            raise HTTPException(
                400, 'Use single-band SAR dB TIFF, at least 256 × 256, max 30 million pixels'
            )
        a = s.read(1).astype('float32')
        if not np.isfinite(a).all() or (s.nodata is not None and np.any(a == s.nodata)):
            raise HTTPException(400, 'Image contains invalid or nodata pixels')
        if np.median(a) > 0:
            raise HTTPException(
                400, 'Expected calibrated SAR backscatter in dB, not RGB or linear intensity'
            )
        return a


def png(a):
    im = Image.fromarray(a)
    im.thumbnail((1200, 1200))
    b = io.BytesIO()
    im.save(b, format='PNG')
    return Response(b.getvalue(), media_type='image/png')


def gray(a):
    return np.uint8(np.clip((a + 40) / 35, 0, 1) * 255)


def features(a):
    if np.std(a) < 1e-7:
        raise HTTPException(400, 'Constant patch has undefined texture features')
    f = extract_patch_features(a)
    if not np.isfinite(f.to_numpy()).all():
        raise HTTPException(400, 'Invalid texture features')
    return f


def make_demo():
    p = DATA / DEMO
    if p.exists():
        return
    rng = np.random.default_rng(42)
    y, x = np.mgrid[:768, :1024]
    mask = ((x - 500) / 230) ** 2 + ((y - 390 - 45 * np.sin(x / 100)) / 105) ** 2 < 1
    a = rng.normal(-15, 4, (768, 1024))
    a[mask] = rng.normal(-27, 1.2, mask.sum())
    with rasterio.open(
        p,
        'w',
        driver='GTiff',
        width=1024,
        height=768,
        count=1,
        dtype='float32',
        crs='EPSG:32616',
        transform=rasterio.transform.from_origin(320000, 3200000, 20, 20),
    ) as s:
        s.write(a.astype('float32'), 1)


make_demo()


@app.get('/')
def home():
    return FileResponse(ROOT / 'static' / 'index.html')


@app.get('/health')
def health():
    return {'status': 'ok', 'model_classes': model().classes_.tolist()}


@app.get('/images')
def images():
    out = []
    seen = set()
    for folder, is_upload in ((DATA, False), (UPLOADS, True)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.name in seen or p.suffix.lower() not in ('.tif', '.tiff') or p.is_symlink():
                continue
            try:
                with rasterio.open(p) as s:
                    out.append(
                        dict(
                            name=p.name,
                            width=s.width,
                            height=s.height,
                            synthetic=p.name == DEMO,
                            uploaded=is_upload,
                        )
                    )
                    seen.add(p.name)
            except Exception:
                continue
    return out


@app.post('/upload')
def upload(file: UploadFile = File(...)):
    if Path(file.filename or '').suffix.lower() not in ('.tif', '.tiff'):
        raise HTTPException(400, 'TIFF only')
    p = UPLOADS / (uuid.uuid4().hex + '.tif')
    try:
        with p.open('wb') as f:
            total = 0
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > 150 * 1024 * 1024:
                    raise HTTPException(413, 'Maximum 150 MB')
                f.write(chunk)
        read_image(p)
    except Exception as e:
        p.unlink(missing_ok=True)
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(400, 'Unreadable TIFF') from e
    return {'name': p.name, 'uploaded': True}


@app.delete('/images/{name}')
def delete_image(name: str):
    if Path(name).name != name or not name.lower().endswith(('.tif', '.tiff')):
        raise HTTPException(400, 'Invalid TIFF name')
    p = UPLOADS / name
    if p.is_file() and not p.is_symlink():
        p.unlink()
        return {'deleted': name}
    if (DATA / name).is_file():
        raise HTTPException(400, 'Built-in dataset and demo scenes cannot be deleted.')
    raise HTTPException(404, 'Uploaded image not found')


@app.get('/images/{name}/preview')
def preview(name: str):
    return png(gray(read_image(path_for(name))))


class Vessel(BaseModel):
    vessel_id: str = Field(min_length=1, max_length=80)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    heading_deg: float = Field(ge=0, lt=360)
    last_ping_before_gap: str | None = None
    first_ping_after_gap: str | None = None


class Request(BaseModel):
    filename: str
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    threshold: float = Field(default=0.5, ge=0, le=1)
    weight_distance: float = Field(default=0.4, ge=0, le=1)
    weight_bearing: float = Field(default=0.3, ge=0, le=1)
    weight_gap: float = Field(default=0.3, ge=0, le=1)
    vessels: list[Vessel] | None = Field(default=None, max_length=5000)
    acquisition_time: str | None = None
    drift_speed_kn: float = Field(default=0.0, ge=0, le=20)
    drift_dir_deg: float = Field(default=0.0, ge=0, lt=360)


def utc(t):
    if not t:
        return None
    try:
        z = pd.Timestamp(t)
        if z.tzinfo is None or pd.isna(z):
            raise ValueError()
        return z.tz_convert('UTC')
    except Exception:
        raise HTTPException(400, 'Timestamps must include timezone, e.g. 2020-01-01T14:00:00Z')


def scene_date(name):
    try:
        date = parse_date_from_filename(name)
        return date.date().isoformat() if date is not None else None
    except ValueError:
        return None


def acquisition_metadata(name, supplied=None):
    t = utc(supplied)
    if t is not None:
        return t, 'user supplied; not independently verified'
    if name == DEMO:
        return pd.Timestamp('2020-01-01T14:00:00Z'), 'synthetic scenario'
    return None, 'filename date only; exact time unknown' if scene_date(name) else 'unknown'


@app.get('/scan-settings')
def scan_settings():
    from ensemble import settings

    model_thresholds = {}
    ckpt_map = {
        'unet': 'unet.pt',
        'expanded': 'unet_expanded.pt',
        'inpe': 'unet_inpe_pretrained.pt',
    }
    for method, fname in ckpt_map.items():
        p = ROOT / fname
        if p.is_file():
            try:
                from train_compare import load_unet
                _, thr = load_unet(p)
                model_thresholds[method] = float(thr)
            except Exception:
                pass
    cmp_path = ROOT / 'comparison_results.json'
    if cmp_path.is_file():
        try:
            cmp_data = json.loads(cmp_path.read_text())
            if 'refined_threshold' in cmp_data:
                model_thresholds['refined'] = float(cmp_data['refined_threshold'])
        except Exception:
            pass
    return {
        'ensemble_threshold': float(settings()['threshold']),
        'saved': (ROOT / 'ensemble_settings.json').is_file(),
        'model_thresholds': model_thresholds,
    }


@app.post('/analyze')
def analyze(r: Request):
    p = path_for(r.filename)
    a = read_image(p)
    x, y = r.x, r.y
    if not (128 <= x <= a.shape[1] - 128 and 128 <= y <= a.shape[0] - 128):
        raise HTTPException(400, 'Select a point at least 128 pixels from each edge')
    patch_image = a[y - 128 : y + 128, x - 128 : x + 128]
    f = features(patch_image)
    prob = float(model().predict_proba(f)[0, list(model().classes_).index(1)])
    loc = None
    with rasterio.open(p) as s:
        if s.crs and not s.transform.is_identity:
            lat, lon = pixel_to_latlon(p, x, y)
            if math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180:
                loc = {'lat': lat, 'lon': lon, 'synthetic': p.name == DEMO}
    t, source = acquisition_metadata(p.name, r.acquisition_time)
    if r.vessels is not None and (p.name == DEMO or not r.acquisition_time or not loc):
        raise HTTPException(
            400, 'Imported AIS requires a real georeferenced image and explicit acquisition time'
        )
    mode = 'No AIS data loaded'
    if r.vessels:
        mode = 'User-provided AIS (unverified)'
    if p.name == DEMO and prob >= r.threshold and loc:
        mode = 'Simulated AIS — fictional vessels'
    ranked = []
    w = np.array([r.weight_distance, r.weight_bearing, r.weight_gap])
    if w.sum() <= 0:
        raise HTTPException(400, 'At least one weight must be positive')
    w = w / w.sum()
    if prob >= r.threshold and loc:
        lat, lon = loc['lat'], loc['lon']
        fleet = r.vessels
        if fleet is None and p.name == DEMO:
            rng = np.random.default_rng(x + y)
            fleet = [
                Vessel(
                    vessel_id=f'SIM-{i + 1:02}',
                    lat=float(np.clip(lat + rng.uniform(-0.4, 0.4), -90, 90)),
                    lon=float(np.clip(lon + rng.uniform(-0.4, 0.4), -180, 180)),
                    heading_deg=float(rng.uniform(0, 360)),
                    last_ping_before_gap=str(t - pd.Timedelta(hours=2))
                    if t is not None and i % 2 == 0
                    else None,
                    first_ping_after_gap=str(t + pd.Timedelta(hours=2))
                    if t is not None and i % 2 == 0
                    else None,
                )
                for i in range(5)
            ]
        for v in fleet or []:
            lp = utc(v.last_ping_before_gap)
            fp = utc(v.first_ping_after_gap)
            hours_before = (
                max(0.0, (t - lp).total_seconds() / 3600.0)
                if (t is not None and lp is not None)
                else 0.0
            )
            t_lat, t_lon = drift_backtrack_latlon(
                lat, lon, hours_before, r.drift_speed_kn, r.drift_dir_deg
            )
            d = float(haversine_km(v.lat, v.lon, t_lat, t_lon))
            ds = _distance_score(d)
            bs = _bearing_score(v.heading_deg, bearing_deg(v.lat, v.lon, t_lat, t_lon))
            gs = _gap_score(lp, fp, t) if t is not None else 0.0
            ranked.append(
                dict(
                    vessel_id=v.vessel_id,
                    lat=v.lat,
                    lon=v.lon,
                    distance_km=d,
                    distance_score=float(ds),
                    bearing_score=float(bs),
                    gap_score=float(gs),
                    suspicion_score=float(w @ np.array([ds, bs, gs])),
                )
            )
        ranked.sort(key=lambda v: v['suspicion_score'], reverse=True)
    return dict(
        status='Potential oil signature' if prob >= r.threshold else 'Below threshold',
        analysis_type='patch',
        method='baseline',
        synthetic=p.name == DEMO,
        scene_date=scene_date(p.name),
        analyzed_at=datetime.now(timezone.utc).isoformat(),
        original=image_data(gray(a)),
        patch_image=image_data(gray(patch_image)),
        oil_probability=prob,
        threshold=r.threshold,
        filename=p.name,
        pixel=[x, y],
        image_source='synthetic demo' if p.name == DEMO else 'user/dataset TIFF',
        location=loc,
        acquisition_time=str(t) if t is not None else None,
        time_source=source,
        ais_source=mode,
        ranked_suspects=ranked,
        escalation_tier=escalation_tier(ranked[0]['suspicion_score']) if ranked else 'NOT ASSESSED',
        features=f.iloc[0].to_dict(),
        weights=w.tolist(),
        notice='Model output is not calibrated certainty. Vessel scores are heuristic investigative leads, not proof. No external alerts are sent.',
    )


def _patch_features_task(args):
    y, x, patch = args
    try:
        return (y, x), features(patch).iloc[0].to_dict()
    except HTTPException:
        return None


def scan_scene(a, stride_override=None):
    h, w = a.shape
    stride = min(256, max(128, math.ceil(math.sqrt(h * w / 500) / 64) * 64))
    stride = stride_override or stride
    ys = sorted(set(range(0, h - 255, stride)) | {h - 256})
    xs = sorted(set(range(0, w - 255, stride)) | {w - 256})
    tasks = [(y, x, a[y : y + 256, x : x + 256]) for y in ys for x in xs]
    rows = []
    coords = []
    if len(tasks) > 16:
        workers = min(4, os.cpu_count() or 2)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_patch_features_task, tasks):
                if res is not None:
                    coords.append(res[0])
                    rows.append(res[1])
    else:
        for item in tasks:
            res = _patch_features_task(item)
            if res is not None:
                coords.append(res[0])
                rows.append(res[1])
    if not rows:
        raise HTTPException(400, 'No valid patches')
    probs = model().predict_proba(pd.DataFrame(rows)[FEATURE_NAMES])[
        :, list(model().classes_).index(1)
    ]
    sums = np.zeros(a.shape, np.float32)
    counts = np.zeros(a.shape, np.uint16)
    for (y, x), v in zip(coords, probs):
        sums[y : y + 256, x : x + 256] += v
        counts[y : y + 256, x : x + 256] += 1
    covered = counts > 0
    np.divide(sums, counts, out=sums, where=covered)
    return sums, covered, len(rows), len(xs) * len(ys), stride


def overlay_image(a, mask):
    rgb = np.repeat(gray(a)[..., None], 3, axis=2)
    rgb[mask] = (rgb[mask] * 0.4 + np.array([255, 72, 50]) * 0.6).astype('uint8')
    return rgb


def mask_for(p):
    folder = ROOT / 'train' / 'masks'
    if not folder.is_dir() or p.name == DEMO:
        return None
    keys = {p.stem.casefold(), p.stem.casefold() + '_mask', 'mask_' + p.stem.casefold()}
    candidates = [
        m
        for m in folder.iterdir()
        if m.is_file()
        and not m.is_symlink()
        and m.suffix.lower() in ('.tif', '.tiff', '.png')
        and m.stem.casefold() in keys
    ]
    if len(candidates) > 1:
        raise ValueError('Multiple matching masks; retain one unambiguous mask.')
    return candidates[0] if candidates else None


def read_truth(p, shape):
    m = mask_for(p)
    if m is None:
        return None, None
    with rasterio.open(m) as src, rasterio.open(p) as scene:
        if src.count != 1 or (src.height, src.width) != shape:
            raise ValueError('Mask must be single-band and match scene dimensions.')
        if src.crs and scene.crs and (
            src.crs != scene.crs or not src.transform.almost_equals(scene.transform)
        ):
            raise ValueError('Mask georeferencing differs from scene.')
        arr = src.read(1)
    if not np.isfinite(arr).all() or not np.isin(arr, [0, 1, 255]).all():
        raise ValueError('Expected binary mask encoded as 0/1 or 0/255; no resizing performed.')
    return arr > 0, m.name


def pixel_metrics(pred, truth, valid):
    tp = int(np.count_nonzero(valid & pred & truth))
    fp = int(np.count_nonzero(valid & pred & ~truth))
    fn = int(np.count_nonzero(valid & ~pred & truth))
    tn = int(np.count_nonzero(valid & ~pred & ~truth))

    def ratio(n, d):
        return n / d if d else None

    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        accuracy=ratio(tp + tn, tp + tn + fp + fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        iou=ratio(tp, tp + fp + fn),
    )


def image_data(a):
    import base64

    return 'data:image/png;base64,' + base64.b64encode(png(a).body).decode('ascii')


@app.get('/images/{name}/segment')
def segment(name: str, threshold: float = 0.5):
    if not 0 <= threshold <= 1:
        raise HTTPException(400, 'Invalid threshold')
    with inference_gate:
        a = read_image(path_for(name))
        scores, covered, *_ = scan_scene(a)
        return png(overlay_image(a, covered & (scores >= threshold)))


@app.get('/images/{name}/scan')
def full_scan(
    name: str,
    threshold: float = 0.5,
    method: str = 'baseline',
    tuned: bool = True,
    acquisition_time: str | None = None,
    tta: bool = False,
    include_map: bool = True,
):
    if method not in ('baseline', 'refined', 'unet', 'expanded', 'ensemble', 'inpe'):
        raise HTTPException(400, 'Unknown method')
    if not 0 <= threshold <= 1:
        raise HTTPException(400, 'Invalid threshold')
    p = path_for(name)
    a = read_image(p)
    acq_time, time_source = acquisition_metadata(name, acquisition_time)
    threshold_source = 'user slider'

    with inference_gate:
        if method == 'ensemble':
            try:
                from ensemble import predict

                try:
                    pred, valid, n, total, stride, threshold = predict(
                        a, None if tuned else threshold, tta=tta
                    )
                except TypeError:
                    pred, valid, n, total, stride, threshold = predict(
                        a, None if tuned else threshold
                    )
                scores = pred.astype(np.float32)
                if tuned:
                    threshold_source = 'ensemble configuration'
            except (ImportError, FileNotFoundError) as e:
                raise HTTPException(400, 'Missing model or dependency: ' + str(e))
        elif method in ('unet', 'expanded', 'inpe'):
            try:
                import torch
                from train_compare import load_unet, predict_unet

                torch.set_num_threads(min(4, os.cpu_count() or 2))
                ckpt_file = {
                    'expanded': 'unet_expanded.pt',
                    'inpe': 'unet_inpe_pretrained.pt',
                    'unet': 'unet.pt',
                }[method]
                net, ckpt_threshold = load_unet(ROOT / ckpt_file)
                if tuned and ckpt_threshold is not None:
                    threshold = float(ckpt_threshold)
                    threshold_source = 'model checkpoint'
                scores = predict_unet(net, a, tta=tta)
                valid = np.ones(a.shape, bool)
                n = total = (math.ceil((a.shape[0] - 256) / 128) + 1) * (
                    math.ceil((a.shape[1] - 256) / 128) + 1
                )
                stride = 128
            except (ImportError, FileNotFoundError) as e:
                raise HTTPException(400, 'Train U-Net first using train_compare.py: ' + str(e))
        else:
            scores, valid, n, total, stride = (
                scan_scene(a, 128) if method == 'refined' else scan_scene(a)
            )
            if method == 'refined' and tuned:
                cmp_path = ROOT / 'comparison_results.json'
                if cmp_path.is_file():
                    try:
                        cmp_data = json.loads(cmp_path.read_text())
                        if 'refined_threshold' in cmp_data:
                            threshold = float(cmp_data['refined_threshold'])
                            threshold_source = 'validation configuration'
                    except Exception:
                        pass

        if method != 'ensemble':
            pred = valid & (scores >= threshold)
        if method == 'refined':
            from refinement import refine

            pred = refine(a, scores, valid, threshold)

    out = dict(
        analysis_type='scene',
        method=method,
        filename=name,
        scene_date=scene_date(name),
        analyzed_at=datetime.now(timezone.utc).isoformat(),
        acquisition_time=str(acq_time) if acq_time is not None else None,
        time_source=time_source,
        ais_source='No AIS data loaded',
        ranked_suspects=[],
        escalation_tier='NOT ASSESSED',
        threshold=threshold,
        threshold_source=threshold_source,
        patches=n,
        total_patches=total,
        stride=stride,
        coverage=float(valid.mean()),
        positive_fraction=float(pred.sum() / valid.sum()),
        original=image_data(gray(a)),
        prediction=image_data(overlay_image(a, pred)),
        ground_truth=None,
        comparison=None,
        metrics=None,
        mask_status='No matching ground truth mask. Detection remains available.',
        synthetic=name == DEMO,
    )
    try:
        truth, mask_name = read_truth(p, a.shape)
        if truth is not None:
            out.update(
                mask_status='Matched: ' + mask_name,
                ground_truth=image_data(np.uint8(truth) * 255),
                metrics=pixel_metrics(pred, truth, valid),
            )
            rgb = np.repeat((gray(a) // 3)[..., None], 3, axis=2)
            rgb[valid & pred & truth] = [46, 204, 151]
            rgb[valid & pred & ~truth] = [255, 93, 94]
            rgb[valid & ~pred & truth] = [255, 193, 75]
            rgb[~valid] = [110, 110, 140]
            out['comparison'] = image_data(rgb)
    except (ValueError, rasterio.errors.RasterioError) as e:
        out['mask_status'] = 'Mask unavailable: ' + str(e)

    from geospatial import spatial_summary

    try:
        out['spatial'] = spatial_summary(
            p, pred, valid, synthetic=name == DEMO, include_map=include_map
        )
    except TypeError:
        out['spatial'] = spatial_summary(p, pred, valid, synthetic=name == DEMO)

    with rasterio.open(p) as src:
        loc = incidents.centroid(src, pred & valid)
    out['location'] = loc
    token = uuid.uuid4().hex
    snapshot = {
        k: out[k]
        for k in (
            'filename',
            'method',
            'threshold',
            'threshold_source',
            'synthetic',
            'location',
            'prediction',
            'original',
            'coverage',
            'scene_date',
            'analyzed_at',
            'acquisition_time',
            'time_source',
            'positive_fraction',
        )
    }
    snapshot['spatial'] = {k: v for k, v in out['spatial'].items() if k != 'map'}
    with scan_lock:
        scan_cache[token] = snapshot
        while len(scan_cache) > 8:
            scan_cache.popitem(last=False)
    out['scan_id'] = token
    return out


@app.get('/metrics')
def metrics():
    p = ROOT / 'metrics.json'
    return (
        json.loads(p.read_text())
        if p.exists()
        else {
            'status': 'not evaluated locally',
            'note': 'Run python evaluate.py after downloading the original labeled dataset. No fabricated metrics.',
        }
    )


@app.get('/model-comparison')
def model_comparison():
    p = ROOT / 'ensemble_results.json'
    if not p.exists():
        return {'status': 'Run tune_ensemble_windows.bat to generate results.'}
    report = json.loads(p.read_text())
    q = ROOT / 'comparison_results.json'
    if q.exists():
        old = json.loads(q.read_text())
        if old.get('test') == report.get('test') and [
            x['scene'] for x in old['results']
        ] == [x['scene'] for x in report['rows']]:
            baseline = {
                k: float(np.mean([r['baseline'][k] for r in old['results']]))
                for k in ['accuracy', 'precision', 'recall', 'f1', 'iou']
            }
            report['macro']['baseline'] = baseline
            for a, b in zip(report['rows'], old['results']):
                a['baseline'] = b['baseline']
    q = ROOT / 'expanded_comparison_results.json'
    report['inpe_native'] = (
        json.loads(q.read_text()).get('inpe_pretrained_test', {}).get('macro')
        if q.exists()
        else None
    )
    return report


class SaveIncident(BaseModel):
    scan_id: str
    acquisition_time: str | None = None
    records: list[dict] = Field(default_factory=list, max_length=20000)
    use_archive: bool = False
    weight_distance: float = Field(default=0.4, ge=0, le=1)
    weight_bearing: float = Field(default=0.3, ge=0, le=1)
    weight_gap: float = Field(default=0.3, ge=0, le=1)
    drift_speed_kn: float = Field(default=0.0, ge=0, le=20)
    drift_dir_deg: float = Field(default=0.0, ge=0, lt=360)


@app.post('/incidents')
def save_incident(r: SaveIncident):
    with scan_lock:
        snapshot = scan_cache.get(r.scan_id)
    if snapshot is None:
        raise HTTPException(404, 'Scan expired; run detection again.')
    if not snapshot['spatial']['predicted_pixels']:
        raise HTTPException(400, 'No positive pixels to register as a potential spill.')
    w = (r.weight_distance, r.weight_bearing, r.weight_gap)
    if sum(w) <= 0:
        raise HTTPException(400, 'At least one weight must be positive')

    payload = dict(snapshot, candidates=[], ais_source='No AIS data loaded')
    payload.setdefault('acquisition_time', None)
    if r.acquisition_time:
        payload.update(
            acquisition_time=str(utc(r.acquisition_time)),
            time_source='user supplied; not independently verified',
        )
    if r.records and r.use_archive:
        raise HTTPException(400, 'Choose either local archive or CSV import.')
    if r.use_archive:
        if snapshot['synthetic'] or not snapshot['location'] or not payload.get('acquisition_time'):
            raise HTTPException(
                400,
                'Archive screening requires real georeferencing and a verified acquisition timestamp.',
            )
        try:
            try:
                candidates, used, missing = ais_archive.candidates(
                    snapshot['location'],
                    payload['acquisition_time'],
                    weights=w,
                    drift_speed_kn=r.drift_speed_kn,
                    drift_dir_deg=r.drift_dir_deg,
                )
            except TypeError:
                candidates, used, missing = ais_archive.candidates(
                    snapshot['location'], payload['acquisition_time']
                )
        except (ValueError, OSError, TypeError, KeyError) as e:
            raise HTTPException(400, 'AIS archive error: ' + str(e))
        if not used:
            raise HTTPException(
                400,
                'No matching daily AIS files in ais_archive. Required: ' + ', '.join(missing),
            )
        payload.update(
            candidates=candidates,
            ais_source='Local MarineCadastre-format archive (user supplied; provenance unverified)',
            ais_files=used,
            ais_missing_days=missing,
        )
    if r.records:
        if snapshot['synthetic'] or not snapshot['location'] or not payload.get('acquisition_time'):
            raise HTTPException(
                400,
                'AIS screening requires real georeferencing and a verified acquisition timestamp.',
            )
        try:
            try:
                payload['candidates'] = incidents.screen(
                    r.records,
                    snapshot['location'],
                    payload['acquisition_time'],
                    weights=w,
                    drift_speed_kn=r.drift_speed_kn,
                    drift_dir_deg=r.drift_dir_deg,
                )
            except TypeError:
                payload['candidates'] = incidents.screen(
                    r.records, snapshot['location'], payload['acquisition_time']
                )
        except (ValueError, TypeError, KeyError, OverflowError) as e:
            raise HTTPException(400, 'Invalid AIS data: ' + str(e))
        payload['ais_source'] = (
            'User-imported AIS observations (unverified); 50 km / previous 6 hours from predicted centroid'
        )
    payload['escalation_tier'] = incidents.candidate_tier(payload['candidates'])
    payload['review_priority'] = ais_archive.review_priority(
        payload['spatial']['area_km2'], payload['synthetic']
    )
    return incidents.save(payload)


@app.get('/incidents')
def incident_list():
    return incidents.listing()


@app.get('/incidents/{key}')
def incident_get(key: str):
    r = incidents.get(key)
    if not r:
        raise HTTPException(404, 'Incident not found')
    return r


class Review(BaseModel):
    status: str


@app.patch('/incidents/{key}')
def incident_review(key: str, r: Review):
    if r.status not in ('Needs review', 'Reviewed', 'Dismissed'):
        raise HTTPException(400, 'Unknown status')
    result = incidents.update(key, r.status)
    if not result:
        raise HTTPException(404, 'Incident not found')
    return result


@app.delete('/incidents/{key}')
def incident_delete(key: str):
    if not incidents.delete(key):
        raise HTTPException(404, 'Incident not found')
    return {'deleted': key}
