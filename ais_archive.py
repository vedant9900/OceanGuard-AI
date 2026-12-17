"""Read local MarineCadastre daily CSV/ZIP files in bounded chunks."""
from contextlib import ExitStack
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from incidents import candidate_tier, compute_track_gap, score_candidate
from oil_spill_pipeline import drift_backtrack_latlon

ARCHIVE = Path(__file__).resolve().parent / 'ais_archive'


def _valid_cog(val):
    if pd.isna(val):
        return None
    f = float(val)
    return f % 360.0 if 0.0 <= f <= 360.0 else None


def _valid_sog(val):
    if pd.isna(val):
        return None
    f = float(val)
    return f if 0.0 <= f < 102.3 else None


def candidates(
    location,
    acquisition,
    radius=50,
    hours=6,
    root=None,
    weights=(0.4, 0.3, 0.3),
    drift_speed_kn=0.0,
    drift_dir_deg=0.0,
):
    root = Path(root or ARCHIVE)
    end = pd.Timestamp(acquisition).tz_convert('UTC')
    start = end - pd.Timedelta(hours=hours)
    dates = pd.date_range(start.normalize(), end.normalize(), freq='D')
    tracks = {}
    used = []
    missing = []

    for day in dates:
        stem = day.strftime('AIS_%Y_%m_%d')
        paths = [root / (stem + '.zip'), root / (stem + '.csv')]
        p = next((cand for cand in paths if cand.is_file()), None)
        if p is None:
            missing.append(stem)
            continue
        used.append(p.name)
        with ExitStack() as stack:
            if p.suffix == '.zip':
                z = stack.enter_context(zipfile.ZipFile(p))
                names = [n for n in z.namelist() if n.lower().endswith('.csv') and not n.endswith('/')]
                if len(names) != 1:
                    raise ValueError('Expected one CSV in ' + p.name)
                if z.getinfo(names[0]).file_size > 8 * 1024 ** 3:
                    raise ValueError('AIS CSV too large')
                f = stack.enter_context(z.open(names[0]))
            else:
                f = stack.enter_context(p.open('rb'))
            cols = ['MMSI', 'BaseDateTime', 'LAT', 'LON']
            optional = ['VesselName', 'SOG', 'COG']
            for c in pd.read_csv(
                f,
                chunksize=100000,
                usecols=lambda n: n in cols + optional,
                dtype={'MMSI': str},
                encoding='utf-8-sig',
            ):
                if not set(cols) <= set(c.columns):
                    raise ValueError('Missing NOAA AIS columns in ' + p.name)
                t = pd.to_datetime(c.BaseDateTime, utc=True, errors='coerce')
                lat = pd.to_numeric(c.LAT, errors='coerce')
                lon = pd.to_numeric(c.LON, errors='coerce')
                sel = (
                    t.between(start, end)
                    & lat.between(-90, 90)
                    & lon.between(-180, 180)
                    & c.MMSI.fillna('').str.fullmatch(r'\d{9}')
                )
                if not sel.any():
                    continue
                c = c.loc[sel].copy()
                c['time'] = t[sel]
                c['lat'] = lat[sel]
                c['lon'] = lon[sel]
                c['hours_before'] = (end - c['time']).dt.total_seconds() / 3600.0
                if drift_speed_kn and drift_speed_kn > 0:
                    targets = [
                        drift_backtrack_latlon(
                            location['lat'], location['lon'], hb, drift_speed_kn, drift_dir_deg
                        )
                        for hb in c['hours_before']
                    ]
                    t_lat = np.array([xy[0] for xy in targets], dtype=np.float64)
                    t_lon = np.array([xy[1] for xy in targets], dtype=np.float64)
                else:
                    t_lat = np.full(len(c), location['lat'], dtype=np.float64)
                    t_lon = np.full(len(c), location['lon'], dtype=np.float64)

                a = (
                    np.sin(np.radians(c.lat.to_numpy() - t_lat) / 2) ** 2
                    + np.cos(np.radians(c.lat.to_numpy()))
                    * np.cos(np.radians(t_lat))
                    * np.sin(np.radians(c.lon.to_numpy() - t_lon) / 2) ** 2
                )
                c['distance'] = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
                c['t_lat'] = t_lat
                c['t_lon'] = t_lon
                c = c[c.distance <= radius]
                for r in c.itertuples():
                    key = r.MMSI
                    entry = tracks.setdefault(key, {'timestamps': [], 'best': None})
                    entry['timestamps'].append(r.time)
                    dt = float(r.hours_before)
                    dist = float(r.distance)
                    cand = dict(
                        vessel_id=key,
                        lat=float(r.lat),
                        lon=float(r.lon),
                        timestamp=r.time.isoformat(),
                        hours_before=dt,
                        distance_km=dist,
                        vessel_name=str(getattr(r, 'VesselName', '')).strip()
                        if pd.notna(getattr(r, 'VesselName', np.nan))
                        else '',
                        cog=_valid_cog(getattr(r, 'COG', np.nan)),
                        sog=_valid_sog(getattr(r, 'SOG', np.nan)),
                        target_lat=float(r.t_lat),
                        target_lon=float(r.t_lon),
                    )
                    prev = entry['best']
                    if prev is None or (dist, dt) < (prev['distance_km'], prev['hours_before']):
                        entry['best'] = cand

    results = []
    for key, entry in tracks.items():
        best = entry['best']
        max_gap_h, gap_score_val = compute_track_gap(entry['timestamps'], end)
        scores = score_candidate(
            best['distance_km'],
            best['lat'],
            best['lon'],
            best['target_lat'],
            best['target_lon'],
            heading_deg=best['cog'],
            gap_score_val=gap_score_val,
            weights=weights,
        )
        row = dict(
            vessel_id=key,
            lat=best['lat'],
            lon=best['lon'],
            timestamp=best['timestamp'],
            hours_before=best['hours_before'],
            distance_km=best['distance_km'],
            vessel_name=best['vessel_name'],
            ping_count=len(entry['timestamps']),
            max_gap_hours=round(max_gap_h, 2),
            **scores,
        )
        if best['cog'] is not None:
            row['cog'] = best['cog']
        if best['sog'] is not None:
            row['sog'] = best['sog']
        results.append(row)

    results.sort(key=lambda r: (-r['suspicion_score'], r['distance_km'], r['hours_before']))
    return results[:50], used, missing


def review_priority(area, synthetic=False):
    if synthetic or area is None:
        return 'Unclassified'
    if area >= 10:
        return 'High'
    if area >= 1:
        return 'Elevated'
    return 'Routine'
