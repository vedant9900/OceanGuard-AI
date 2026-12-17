import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import ais_archive
import app
import incidents


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        with zipfile.ZipFile(self.root / 'AIS_2019_08_16.zip', 'w') as z:
            z.writestr(
                'data.csv',
                'MMSI,BaseDateTime,LAT,LON,VesselName,COG,SOG\n'
                '123456789,2019-08-16T00:30:00,29,-89,Fixture vessel,45,10.5\n'
                '123456789,2019-08-16T01:00:00,29.1,-89,Fixture vessel,45,10.5\n'
                '987654321,2019-08-16T03:00:00,29,-89,Future,10,5.0\n'
                '222222222,2019-08-16T00:30:00,40,-89,Far,90,12.0\n',
            )

    def tearDown(self):
        self.tmp.cleanup()

    def test_archive(self):
        r, u, m = ais_archive.candidates(
            {'lat': 29, 'lon': -89}, '2019-08-16T02:00:00Z', root=self.root
        )
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]['distance_km'], 0)
        self.assertEqual(r[0]['vessel_name'], 'Fixture vessel')
        self.assertEqual(r[0]['ping_count'], 2)
        self.assertEqual(r[0]['cog'], 45.0)
        self.assertIsNotNone(r[0]['bearing_score'])
        self.assertIsNotNone(r[0]['suspicion_score'])
        self.assertEqual(len(u), 1)
        self.assertEqual(m, ['AIS_2019_08_15'])

    def test_priority(self):
        for a, p in [(0.1, 'Routine'), (1, 'Elevated'), (10, 'High'), (None, 'Unclassified')]:
            self.assertEqual(ais_archive.review_priority(a), p)
        self.assertEqual(ais_archive.review_priority(30, True), 'Unclassified')

    def test_drift_backtracking_screen(self):
        records = [
            {
                'vessel_id': 'DRIFT-1',
                'lat': 29.0,
                'lon': -89.0,
                'timestamp': '2019-08-16T00:00:00Z',
                'heading_deg': 0.0,
            }
        ]
        # Slick at 02:00 is 2h south after drifting south (180 deg) at 10 kn -> backtracks north (~37 km)
        res_no_drift = incidents.screen(
            records,
            {'lat': 28.667, 'lon': -89.0},
            '2019-08-16T02:00:00Z',
            drift_speed_kn=0.0,
        )
        res_drift = incidents.screen(
            records,
            {'lat': 28.667, 'lon': -89.0},
            '2019-08-16T02:00:00Z',
            drift_speed_kn=10.0,
            drift_dir_deg=180.0,
        )
        self.assertLess(res_drift[0]['distance_km'], res_no_drift[0]['distance_km'])
        self.assertLess(res_drift[0]['distance_km'], 1.0)

    def test_api(self):
        snap = dict(
            filename='fixture.tif',
            method='ensemble',
            threshold=0.3,
            synthetic=False,
            location={'lat': 29, 'lon': -89},
            prediction='data:image/png;base64,PRED',
            original='data:image/png;base64,ORIG',
            coverage=1,
            spatial={'predicted_pixels': 100, 'area_km2': 2},
        )
        with (
            patch.object(incidents, 'DB', self.root / 'test.sqlite3'),
            patch.object(ais_archive, 'ARCHIVE', self.root),
            patch.dict(app.scan_cache, {'fixture': snap}),
        ):
            c = TestClient(app.app)
            r = c.post(
                '/incidents',
                json={
                    'scan_id': 'fixture',
                    'acquisition_time': '2019-08-16T02:00:00Z',
                    'use_archive': True,
                },
            )
            self.assertEqual(r.status_code, 200, r.text)
            j = r.json()
            self.assertEqual(j['review_priority'], 'Elevated')
            self.assertEqual(len(j['candidates']), 1)
            self.assertIn(j['escalation_tier'], ('LOG ONLY', 'HUMAN REVIEW', 'AUTO-ESCALATE'))
            self.assertEqual(j['ais_missing_days'], ['AIS_2019_08_15'])
            got = c.get('/incidents/' + j['id'])
            self.assertEqual(got.status_code, 200)
            self.assertEqual(got.json()['prediction'], 'data:image/png;base64,PRED')
            listed = c.get('/incidents').json()
            self.assertEqual(len(listed), 1)
            self.assertNotIn('prediction', listed[0])
            self.assertEqual(
                c.patch('/incidents/' + j['id'], json={'status': 'Reviewed'}).json()['status'],
                'Reviewed',
            )
            self.assertEqual(
                c.post('/incidents', json={'scan_id': 'fixture', 'use_archive': True}).status_code,
                400,
            )
            empty = c.post('/incidents', json={'scan_id': 'fixture'}).json()
            self.assertEqual(empty['ais_source'], 'No AIS data loaded')
            self.assertEqual(empty['candidates'], [])
            self.assertEqual(empty['review_priority'], 'Elevated')
            self.assertEqual(empty['escalation_tier'], 'NOT ASSESSED')
            self.assertEqual(
                c.post(
                    '/incidents',
                    json={
                        'scan_id': 'fixture',
                        'acquisition_time': '2019-09-01T02:00:00Z',
                        'use_archive': True,
                    },
                ).status_code,
                400,
            )
            self.assertEqual(c.delete('/incidents/' + j['id']).status_code, 200)
            self.assertEqual(c.get('/incidents/' + j['id']).status_code, 404)


if __name__ == '__main__':
    unittest.main()
