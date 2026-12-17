"""Local incident register and time-aware screening of imported AIS observations."""
from contextlib import closing
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from rasterio.warp import transform
from oil_spill_pipeline import (
    _bearing_score,
    _distance_score,
    _gap_score,
    bearing_deg,
    drift_backtrack_latlon,
    escalation_tier,
    haversine_km,
)

DB = Path(__file__).resolve().parent / 'incidents.sqlite3'
IMAGE_FIELDS = ('original', 'prediction')


def connect():
    c = sqlite3.connect(DB, timeout=30.0)
    c.row_factory = sqlite3.Row
    try:
        c.execute('PRAGMA journal_mode=WAL')
    except sqlite3.OperationalError:
        pass
    c.execute(
        'CREATE TABLE IF NOT EXISTS incidents '
        '(id TEXT PRIMARY KEY, created TEXT, status TEXT, payload TEXT)'
    )
    c.execute(
        'CREATE TABLE IF NOT EXISTS incident_images '
        '(id TEXT PRIMARY KEY, original TEXT, prediction TEXT)'
    )
    c.execute(
        'CREATE INDEX IF NOT EXISTS idx_incidents_created ON incidents(created DESC)'
    )
    return c


def _row_to_dict(row, images_row=None):
    data = json.loads(row['payload'])
    if images_row is not None:
        for k in IMAGE_FIELDS:
            if images_row[k] is not None:
                data[k] = images_row[k]
    return dict(id=row['id'], created=row['created'], status=row['status'], **data)


def save(payload):
    key = 'OG-' + uuid.uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()
    meta = {k: v for k, v in payload.items() if k not in IMAGE_FIELDS}
    orig = payload.get('original')
    pred = payload.get('prediction')
    with closing(connect()) as c:
        with c:
            c.execute(
                'INSERT INTO incidents VALUES (?,?,?,?)',
                (key, now, 'Needs review', json.dumps(meta, allow_nan=False)),
            )
            if orig is not None or pred is not None:
                c.execute(
                    'INSERT INTO incident_images VALUES (?,?,?)',
                    (key, orig, pred),
                )
    return get(key)


def get(key):
    with closing(connect()) as c:
        r = c.execute('SELECT * FROM incidents WHERE id=?', (key,)).fetchone()
        if not r:
            return None
        img = c.execute(
            'SELECT original, prediction FROM incident_images WHERE id=?', (key,)
        ).fetchone()
    return _row_to_dict(r, img)


def listing(limit=200):
    with closing(connect()) as c:
        rows = c.execute(
            'SELECT id, created, status, payload FROM incidents ORDER BY created DESC LIMIT ?',
            (limit,),
        ).fetchall()
    return [
        dict(
            id=r['id'],
            created=r['created'],
            status=r['status'],
            **{k: v for k, v in json.loads(r['payload']).items() if k not in IMAGE_FIELDS},
        )
        for r in rows
    ]


def update(key, status):
    with closing(connect()) as c:
        with c:
            c.execute('UPDATE incidents SET status=? WHERE id=?', (status, key))
    return get(key)


def delete(key):
    with closing(connect()) as c:
        with c:
            cur = c.execute('DELETE FROM incidents WHERE id=?', (key,))
            c.execute('DELETE FROM incident_images WHERE id=?', (key,))
            return cur.rowcount > 0


def centroid(src, pred):
    if not src.crs or src.transform.is_identity or not pred.any():
        return None
    n = pred.sum()
    y = float(np.arange(pred.shape[0]) @ pred.sum(axis=1) / n)
    x = float(np.arange(pred.shape[1]) @ pred.sum(axis=0) / n)
    xx, yy = src.transform @ (x + 0.5, y + 0.5)
    lon, lat = transform(src.crs, 'EPSG:4326', [xx], [yy])
    lat, lon = lat[0], lon[0]
    return (
        dict(lat=lat, lon=lon)
        if math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180
        else None
    )


def score_candidate(
    distance_km,
    lat,
    lon,
    target_lat,
    target_lon,
    heading_deg=None,
    gap_score_val=0.0,
    weights=(0.4, 0.3, 0.3),
):
    """Compute unified heuristic scores for a candidate vessel observation."""
    d_score = float(_distance_score(distance_km))
    b_score = None
    if heading_deg is not None and math.isfinite(heading_deg):
        hdg = float(heading_deg) % 360.0
        b_score = float(_bearing_score(hdg, bearing_deg(lat, lon, target_lat, target_lon)))
    g_score = float(np.clip(gap_score_val, 0.0, 1.0))

    wd, wb, wg = (float(w) for w in weights)
    if b_score is None:
        denom = wd + wg
        total = (wd * d_score + wg * g_score) / denom if denom > 0 else d_score
    else:
        denom = wd + wb + wg
        total = (wd * d_score + wb * b_score + wg * g_score) / denom if denom > 0 else d_score
    return dict(
        distance_score=d_score,
        bearing_score=b_score,
        gap_score=g_score,
        suspicion_score=float(total),
    )


def compute_track_gap(timestamps, acq_time, min_gap_hours=1.0):
    """Return max reporting silence (hours) across a vessel's pings or before acquisition."""
    if not timestamps:
        return 0.0, 0.0
    ordered = sorted(timestamps)
    max_gap = 0.0
    for a, b in zip(ordered, ordered[1:]):
        gap = (b - a).total_seconds() / 3600.0
        if gap > max_gap:
            max_gap = gap
    silent_to_acq = max(0.0, (acq_time - ordered[-1]).total_seconds() / 3600.0)
    effective_gap = max(max_gap, silent_to_acq)
    if effective_gap < min_gap_hours:
        return max_gap, 0.0
    if max_gap >= min_gap_hours:
        return max_gap, 1.0
    return silent_to_acq, 0.75


def candidate_tier(candidates):
    if not candidates:
        return 'NOT ASSESSED'
    top = max(float(c.get('suspicion_score') or 0.0) for c in candidates)
    return escalation_tier(top)


def _optional_float(val):
    if val is None or val == '':
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def screen(
    records,
    location,
    acquisition,
    radius=50,
    hours=6,
    weights=(0.4, 0.3, 0.3),
    drift_speed_kn=0.0,
    drift_dir_deg=0.0,
):
    t = pd.Timestamp(acquisition)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError('Use an explicit timezone-aware acquisition timestamp.')
    t_utc = t.tz_convert('UTC')
    tracks = {}
    for r in records:
        ts_raw = r.get('timestamp') or r.get('last_ping_before_gap')
        ts = pd.Timestamp(ts_raw)
        lat = float(r['lat'])
        lon = float(r['lon'])
        key = str(r['vessel_id']).strip()
        if not key or pd.isna(ts) or ts.tzinfo is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError('Invalid AIS identifier, coordinates or timestamp.')
        ts_utc = ts.tz_convert('UTC')
        dt = (t_utc - ts_utc).total_seconds() / 3600.0
        if not 0 <= dt <= hours:
            continue
        target_lat, target_lon = drift_backtrack_latlon(
            location['lat'], location['lon'], dt, drift_speed_kn, drift_dir_deg
        )
        d = float(haversine_km(lat, lon, target_lat, target_lon))
        if d > radius:
            continue
        hdg = _optional_float(r.get('heading_deg') if r.get('heading_deg') is not None else r.get('cog'))
        sog = _optional_float(r.get('sog'))
        lp = r.get('last_ping_before_gap')
        fp = r.get('first_ping_after_gap')
        explicit_gap = None
        if lp or fp:
            lp_ts = pd.Timestamp(lp).tz_convert('UTC') if lp else None
            fp_ts = pd.Timestamp(fp).tz_convert('UTC') if fp else None
            explicit_gap = _gap_score(lp_ts, fp_ts, t_utc)
        entry = tracks.setdefault(key, {'obs': [], 'timestamps': []})
        entry['timestamps'].append(ts_utc)
        entry['obs'].append(
            dict(
                vessel_id=key,
                lat=lat,
                lon=lon,
                timestamp=ts.isoformat(),
                hours_before=dt,
                distance_km=d,
                heading_deg=hdg,
                sog=sog,
                vessel_name=str(r.get('vessel_name') or '').strip(),
                target_lat=target_lat,
                target_lon=target_lon,
                explicit_gap=explicit_gap,
            )
        )

    out = []
    for key, entry in tracks.items():
        best_obs = min(entry['obs'], key=lambda o: (o['distance_km'], o['hours_before']))
        max_gap_h, track_gap_score = compute_track_gap(entry['timestamps'], t_utc)
        gap_val = (
            best_obs['explicit_gap']
            if best_obs['explicit_gap'] is not None
            else track_gap_score
        )
        scores = score_candidate(
            best_obs['distance_km'],
            best_obs['lat'],
            best_obs['lon'],
            best_obs['target_lat'],
            best_obs['target_lon'],
            heading_deg=best_obs['heading_deg'],
            gap_score_val=gap_val,
            weights=weights,
        )
        row = dict(
            vessel_id=key,
            lat=best_obs['lat'],
            lon=best_obs['lon'],
            timestamp=best_obs['timestamp'],
            hours_before=best_obs['hours_before'],
            distance_km=best_obs['distance_km'],
            ping_count=len(entry['obs']),
            max_gap_hours=round(max_gap_h, 2),
            **scores,
        )
        if best_obs['vessel_name']:
            row['vessel_name'] = best_obs['vessel_name']
        if best_obs['heading_deg'] is not None:
            row['cog'] = best_obs['heading_deg']
        if best_obs['sog'] is not None:
            row['sog'] = best_obs['sog']
        out.append(row)
    return sorted(out, key=lambda r: (-r['suspicion_score'], r['distance_km'], r['hours_before']))[:50]
