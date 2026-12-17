import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
from fastapi.testclient import TestClient
import app as og
import ensemble
import refinement
from train_compare import UNet


class SceneScan(unittest.TestCase):
    def test_metrics(self):
        p = np.array([[1, 1], [0, 0]], bool)
        t = np.array([[1, 0], [1, 0]], bool)
        m = og.pixel_metrics(p, t, np.ones_like(p))
        self.assertEqual([m[k] for k in ('tp', 'fp', 'fn', 'tn')], [1, 1, 1, 1])
        self.assertAlmostEqual(m['iou'], 1 / 3)
        self.assertEqual(m['f1'], 0.5)
        m = og.pixel_metrics(p, t, np.array([[1, 0], [0, 0]], bool))
        self.assertEqual(m['accuracy'], 1)
        self.assertEqual(m['fp'], 0)
        m = og.pixel_metrics(~p & p, ~p & p, np.ones_like(p))
        self.assertIsNone(m['iou'])

    def test_endpoints(self):
        og.model()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / 'train/images'
            masks = root / 'train/masks'
            data.mkdir(parents=True)
            masks.mkdir()
            name = 'fixture.tif'
            rng = np.random.default_rng(4)
            a = rng.normal(-15, 3, (256, 256)).astype('float32')
            truth = np.zeros((256, 256), np.uint8)
            truth[:128] = 255

            def write(p, arr):
                with rasterio.open(
                    p,
                    'w',
                    driver='GTiff',
                    width=arr.shape[1],
                    height=arr.shape[0],
                    count=1,
                    dtype=arr.dtype,
                    crs='EPSG:32616',
                    transform=from_origin(320000, 3200000, 20, 20),
                ) as f:
                    f.write(arr, 1)

            write(data / name, a)
            with patch.object(og, 'ROOT', root), patch.object(og, 'DATA', data):
                c = TestClient(og.app)
                url = f'/images/{name}/scan?threshold=0'
                r = c.get(url)
                self.assertEqual(r.status_code, 200, r.text[:200])
                self.assertIsNone(r.json()['metrics'])
                self.assertEqual(r.json()['coverage'], 1)
                write(masks / 'fixture_mask.tif', truth)
                r = c.get(url)
                self.assertEqual(r.status_code, 200)
                j = r.json()
                self.assertEqual(j['metrics']['tp'], 32768)
                self.assertEqual(j['metrics']['fp'], 32768)
                self.assertEqual(j['metrics']['iou'], 0.5)
                self.assertTrue(j['comparison'].startswith('data:image/png;base64,'))
                self.assertEqual(j['patches'], 1)
                self.assertEqual(j['method'], 'baseline')
                self.assertEqual(j['analysis_type'], 'scene')
                self.assertEqual(j['threshold'], 0)
                self.assertEqual(j['spatial']['predicted_pixels'], 65536)
                self.assertEqual(j['ais_source'], 'No AIS data loaded')
                self.assertFalse(j['ranked_suspects'])
                self.assertNotIn('oil_probability', j)
                write(masks / 'fixture_mask.tif', truth[:128])
                j = c.get(url).json()
                self.assertIsNone(j['metrics'])
                self.assertIn('dimensions', j['mask_status'])
                self.assertEqual(c.get(f'/images/{name}/scan?threshold=2').status_code, 400)
                self.assertEqual(c.get('/images/missing.tif/scan').status_code, 404)
                self.assertEqual(c.get(url + '&method=refined').status_code, 200)
                self.assertEqual(c.get(url + '&method=unet').status_code, 400)

    def test_unet_scan_preserves_acquisition_time_and_threshold(self):
        c = TestClient(og.app)
        net = UNet()
        scores = np.full((256, 256), 0.4, dtype=np.float32)
        with (
            patch('train_compare.load_unet', return_value=(net, 0.3)),
            patch('train_compare.predict_unet', return_value=scores),
            patch.object(og, 'read_image', return_value=np.full((256, 256), -15.0, np.float32)),
            patch.object(og, 'read_truth', return_value=(None, None)),
            patch('geospatial.spatial_summary', return_value={'area_km2': None, 'predicted_pixels': 65536}),
            patch.object(og.incidents, 'centroid', return_value={'lat': 29.0, 'lon': -89.0}),
        ):
            r = c.get(
                '/images/synthetic_demo.tif/scan?method=unet&threshold=0.8&acquisition_time=2020-01-01T14:00:00Z'
            )
            self.assertEqual(r.status_code, 200, r.text)
            j = r.json()
            self.assertEqual(j['threshold'], 0.3)
            self.assertEqual(j['threshold_source'], 'model checkpoint')
            self.assertIn('2020-01-01', j['acquisition_time'])
            self.assertEqual(j['positive_fraction'], 1.0)

            j_override = c.get(
                '/images/synthetic_demo.tif/scan?method=unet&threshold=0.8&tuned=false&acquisition_time=2020-01-01T14:00:00Z'
            ).json()
            self.assertEqual(j_override['threshold'], 0.8)
            self.assertEqual(j_override['threshold_source'], 'user slider')
            self.assertEqual(j_override['positive_fraction'], 0.0)

    def test_real_patch_no_simulated_ships_and_verified_time(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            name = '20190816.tif'
            with rasterio.open(
                data / name,
                'w',
                driver='GTiff',
                width=256,
                height=256,
                count=1,
                dtype='float32',
                crs='EPSG:32616',
                transform=from_origin(320000, 3200000, 20, 20),
            ) as f:
                f.write(
                    np.random.default_rng(1).normal(-15, 3, (256, 256)).astype('float32'), 1
                )
            with patch.object(og, 'DATA', data):
                c = TestClient(og.app)
                req = dict(filename=name, x=128, y=128, threshold=0)
                j = c.post('/analyze', json=req).json()
                self.assertEqual(j['ais_source'], 'No AIS data loaded')
                self.assertEqual(j['ranked_suspects'], [])
                self.assertEqual(j['escalation_tier'], 'NOT ASSESSED')
                self.assertEqual(j['scene_date'], '2019-08-16')
                self.assertIsNone(j['acquisition_time'])
                loc = j['location']
                vessel = dict(
                    vessel_id='fixture', lat=loc['lat'], lon=loc['lon'], heading_deg=0
                )
                self.assertEqual(
                    c.post('/analyze', json={**req, 'vessels': [vessel]}).status_code, 400
                )
                j = c.post(
                    '/analyze',
                    json={
                        **req,
                        'vessels': [vessel],
                        'acquisition_time': '2019-08-16T14:00:00Z',
                    },
                ).json()
                self.assertEqual(j['ranked_suspects'][0]['vessel_id'], 'fixture')
                self.assertIn('unverified', j['ais_source'])

    def test_ensemble_saved_and_override(self):
        cfg = dict(weights=[0.5, 0.25, 0.25], threshold=0.3, min_area=64)
        a = np.full((256, 256), 0.4, np.float32)
        valid = np.ones_like(a, bool)
        maps = ([a, a, a], valid, 1, 1, 128)
        c = TestClient(og.app)
        with (
            patch.object(ensemble, 'settings', return_value=cfg),
            patch.object(ensemble, 'maps', return_value=maps),
            patch.object(og, 'read_image', return_value=a),
            patch.object(og, 'path_for') as path,
            patch.object(og, 'read_truth', return_value=(None, None)),
            patch(
                'geospatial.spatial_summary',
                return_value={'area_km2': None, 'predicted_pixels': 65536},
            ),
            patch.object(og.incidents, 'centroid', return_value={'lat': 29, 'lon': -89}),
        ):
            path.return_value = og.DATA / og.DEMO
            self.assertEqual(c.get('/scan-settings').json()['ensemble_threshold'], 0.3)
            r = c.get('/images/synthetic_demo.tif/scan?method=ensemble&threshold=0.8')
            self.assertEqual(r.status_code, 200, r.text[:200])
            j = r.json()
            self.assertEqual(j['threshold'], 0.3)
            self.assertEqual(j['threshold_source'], 'ensemble configuration')
            self.assertEqual(j['positive_fraction'], 1)
            j = c.get(
                '/images/synthetic_demo.tif/scan?method=ensemble&threshold=0.8&tuned=false'
            ).json()
            self.assertEqual(j['threshold'], 0.8)
            self.assertEqual(j['threshold_source'], 'user slider')
            self.assertEqual(j['positive_fraction'], 0)

    def test_refinement_and_zero_weight_skip(self):
        sar = np.full((320, 320), -14.0, np.float32)
        sar[40:240, 40:240] = -26.0
        scores = np.full((320, 320), 0.9, np.float32)
        valid = np.ones_like(sar, bool)
        cont = refinement.refine_scores(sar, scores, valid)
        self.assertGreater(cont[140, 140], 0.5)
        self.assertAlmostEqual(float(cont[10, 10]), 0.0)
        mask = refinement.refine(sar, scores, valid, 0.5)
        self.assertTrue(mask[140, 140])

        net = UNet()
        with (
            patch('app.scan_scene', side_effect=AssertionError('RF should be skipped')),
            patch('train_compare.load_unet', return_value=(net, 0.3)),
            patch('train_compare.predict_unet', return_value=np.full((256, 256), 0.5, np.float32)),
        ):
            maps_out, *_ = ensemble.maps(np.full((256, 256), -15.0, np.float32), weights=[1, 0, 0])
            self.assertEqual(len(maps_out), 3)
            self.assertTrue(np.all(maps_out[2] == 0))


if __name__ == '__main__':
    unittest.main()
