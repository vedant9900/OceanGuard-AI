"""Area estimates and georeferenced visualization; no invented coordinates."""
import base64, io, math
import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.transform import from_bounds
from pyproj import CRS

def spatial_summary(path, pred, valid, synthetic=False, include_map=True):
    out=dict(predicted_pixels=int(np.count_nonzero(pred & valid)),area_km2=None,scanned_km2=None,area_method=None,map=None,synthetic=synthetic,notice=None,map_notice=None)
    with rasterio.open(path) as s:
        if pred.shape!=(s.height,s.width) or valid.shape!=pred.shape: raise ValueError('Mask and raster shape mismatch')
        mask=pred & valid; t=s.transform
        if not s.crs or t.is_identity or abs(t.a*t.e-t.b*t.d)==0:
            out['notice']='No usable affine georeferencing; area and map unavailable.'; return out
        try:
            crs=CRS.from_user_input(s.crs)
            if crs.is_projected:
                factors=[ax.unit_conversion_factor for ax in crs.axis_info[:2]]
                pixel=abs(t.a*t.e-t.b*t.d)*factors[0]*factors[1]/1e6
                if not math.isfinite(pixel) or pixel<=0: raise ValueError('Invalid pixel area')
                out.update(area_km2=float(mask.sum()*pixel),scanned_km2=float(valid.sum()*pixel),area_method='Projected grid area (approximate; projection distortion not corrected)')
            elif crs.is_geographic and abs(t.b)<1e-12 and abs(t.d)<1e-12 and all(abs(ax.unit_conversion_factor-math.pi/180)<1e-10 for ax in crs.axis_info[:2]):
                geod=crs.get_geod(); rows=np.arange(s.height); lats=t.f+t.e*rows
                if np.max(np.abs(np.r_[lats,lats[-1]+t.e]))>90 or abs(t.a)>=180: raise ValueError('Invalid geographic pixel bounds')
                areas=np.array([abs(geod.polygon_area_perimeter([t.c,t.c+t.a,t.c+t.a,t.c],[y,y,y+t.e,y+t.e])[0])/1e6 for y in lats]); out.update(area_km2=float(areas@mask.sum(axis=1)),scanned_km2=float(areas@valid.sum(axis=1)),area_method='Ellipsoidal pixel area by latitude row')
            else: out['notice']='Area unavailable for this CRS or rotated geographic grid.'
        except Exception as e: out['notice']='Area unavailable: '+str(e)
        if synthetic:
            out['map_notice']='Synthetic scene: real-world map withheld.'; return out
        if not include_map:
            out['map_notice']='Web Mercator overlay skipped.'; return out
        try:
            west,south,east,north=transform_bounds(s.crs,'EPSG:4326',*s.bounds,densify_pts=21)
            if not (-180<=west<east<=180 and -85<south<north<85 and east-west<180): raise ValueError('Map extent outside supported bounds or crosses antimeridian')
            l,b,r,u=transform_bounds(s.crs,'EPSG:3857',*s.bounds,densify_pts=21)
            if not all(map(math.isfinite,[l,b,r,u])) or r<=l or u<=b: raise ValueError('Invalid projected bounds')
            scale=1024/max(r-l,u-b); w=max(1,round((r-l)*scale)); h=max(1,round((u-b)*scale))
            dest=np.zeros((h,w),np.uint8)
            reproject(mask.astype(np.uint8),dest,src_transform=t,src_crs=s.crs,dst_transform=from_bounds(l,b,r,u,w,h),dst_crs='EPSG:3857',resampling=Resampling.max)
            rgba=np.zeros((h,w,4),np.uint8); rgba[dest>0]=[255,76,65,175]
            buf=io.BytesIO(); Image.fromarray(rgba).save(buf,format='PNG')
            w2,s2,e2,n2=transform_bounds('EPSG:3857','EPSG:4326',l,b,r,u)
            out['map']=dict(bounds=[[s2,w2],[n2,e2]],overlay='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii'))
            out['map_notice']='Display overlay resampled to Web Mercator (max 1024 pixels per side); area calculated on original grid.'
        except Exception as e: out['map_notice']='Map unavailable: '+str(e)
    return out
