import tempfile, unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from geospatial import spatial_summary

class GeographyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.p=Path(self.tmp.name)/'scene.tif'; self.pred=np.zeros((10,10),bool); self.pred[:2,:5]=True; self.valid=np.ones_like(self.pred)
    def tearDown(self): self.tmp.cleanup()
    def write(self,crs,transform):
        with rasterio.open(self.p,'w',driver='GTiff',width=10,height=10,count=1,dtype='float32',crs=crs,transform=transform) as f: f.write(np.ones((10,10),np.float32),1)
    def test_projected(self):
        self.write('EPSG:32616',from_origin(320000,3200000,20,20)); self.valid[0,0]=False; r=spatial_summary(self.p,self.pred,self.valid); self.assertAlmostEqual(r['area_km2'],.0036); self.assertAlmostEqual(r['scanned_km2'],.0396); self.assertTrue(r['map']['overlay'].startswith('data:image/png;base64,'))
    def test_geographic(self):
        self.write('EPSG:4326',from_origin(-90,30,.001,.001)); r=spatial_summary(self.p,self.pred,self.valid); self.assertTrue(.10<r['area_km2']<.12); self.assertIsNotNone(r['map'])
    def test_no_crs(self):
        self.write(None,from_origin(320000,3200000,20,20)); r=spatial_summary(self.p,self.pred,self.valid); self.assertIsNone(r['area_km2']); self.assertIsNone(r['map'])
    def test_synthetic(self):
        self.write('EPSG:32616',from_origin(320000,3200000,20,20)); r=spatial_summary(self.p,self.pred,self.valid,True); self.assertAlmostEqual(r['area_km2'],.004); self.assertIsNone(r['map'])
    def test_empty(self):
        self.write('EPSG:32616',from_origin(320000,3200000,20,20)); self.pred[:]=False; self.assertEqual(spatial_summary(self.p,self.pred,self.valid)['area_km2'],0)
if __name__=='__main__': unittest.main()
