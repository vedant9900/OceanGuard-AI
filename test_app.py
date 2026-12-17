import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
from fastapi.testclient import TestClient
import app as og
from app import DEMO, app

c = TestClient(app)


class Smoke(unittest.TestCase):
    def test_health(self):
        self.assertEqual(c.get('/health').status_code, 200)

    def test_home(self):
        self.assertIn('OceanGuard AI', c.get('/').text)

    def test_images(self):
        self.assertTrue(any(i['synthetic'] for i in c.get('/images').json()))

    def test_preview(self):
        self.assertEqual(
            c.get(f'/images/{DEMO}/preview').headers['content-type'], 'image/png'
        )

    def test_detection(self):
        r = c.post('/analyze', json=dict(filename=DEMO, x=512, y=390, threshold=0))
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertTrue(j['location']['synthetic'])
        self.assertEqual(j['ais_source'], 'Simulated AIS — fictional vessels')
        self.assertEqual(len(j['ranked_suspects']), 5)
        self.assertTrue(0 <= j['oil_probability'] <= 1)
        self.assertEqual(j['method'], 'baseline')
        self.assertEqual(j['analysis_type'], 'patch')
        self.assertTrue(j['patch_image'].startswith('data:image/png;base64,'))
        self.assertTrue(j['original'].startswith('data:image/png;base64,'))
        self.assertTrue(j['analyzed_at'])

    def test_invalid(self):
        self.assertEqual(
            c.post('/analyze', json=dict(filename=DEMO, x=1, y=2)).status_code, 400
        )

    def test_segment(self):
        self.assertEqual(
            c.get(f'/images/{DEMO}/segment').headers['content-type'], 'image/png'
        )

    def test_metrics(self):
        self.assertEqual(c.get('/metrics').status_code, 200)

    def test_scan_settings(self):
        r = c.get('/scan-settings')
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertIn('ensemble_threshold', j)
        self.assertIn('model_thresholds', j)

    def test_missing(self):
        self.assertEqual(c.get('/images/missing.tif/preview').status_code, 404)

    def test_no_fake_real_ais(self):
        self.assertEqual(
            c.post(
                '/analyze',
                json=dict(filename=DEMO, x=512, y=390, threshold=0, vessels=[]),
            ).status_code,
            400,
        )

    def test_upload_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tif_bytes = io.BytesIO()
            with rasterio.MemoryFile() as mem:
                with mem.open(
                    driver='GTiff',
                    width=256,
                    height=256,
                    count=1,
                    dtype='float32',
                    crs='EPSG:32616',
                    transform=from_origin(320000, 3200000, 20, 20),
                ) as dst:
                    dst.write(
                        np.random.default_rng(7)
                        .normal(-15, 2, (256, 256))
                        .astype('float32'),
                        1,
                    )
                tif_bytes = mem.read()
            with patch.object(og, 'UPLOADS', tmp_path):
                up = c.post(
                    '/upload',
                    files={'file': ('scene.tif', tif_bytes, 'image/tiff')},
                )
                self.assertEqual(up.status_code, 200, up.text)
                name = up.json()['name']
                self.assertTrue((tmp_path / name).is_file())
                self.assertTrue(
                    any(
                        i['name'] == name and i.get('uploaded')
                        for i in c.get('/images').json()
                    )
                )
                self.assertEqual(c.delete(f'/images/{name}').status_code, 200)
                self.assertFalse((tmp_path / name).exists())
                self.assertEqual(c.delete(f'/images/{DEMO}').status_code, 400)


if __name__ == '__main__':
    unittest.main()
