from pathlib import Path
import json, shutil, cv2, numpy as np, rasterio
from pyproj import Transformer
ROOT = Path(__file__).resolve().parents[2]
out = ROOT / 'data_hires' / 'lidar_registered'
out.mkdir(exist_ok=True)
tr=Transformer.from_crs('EPSG:4326','EPSG:26912',always_xy=True)
count=0
for meta_path in sorted((ROOT / 'data_hires' / 'annotation_crops').glob('*.json')):
    crop=meta_path.stem; meta=json.loads(meta_path.read_text())
    src_path = ROOT / 'data_hires' / 'derived' / crop / 'hillshade_315.tif'
    if not src_path.is_file():
        legacy_png = ROOT / 'data_hires' / 'lidar_crops' / f'{crop}.png'
        legacy_meta = ROOT / 'data_hires' / 'lidar_crops' / f'{crop}.json'
        if legacy_png.is_file() and legacy_meta.is_file():
            old = json.loads(legacy_meta.read_text())
            keys = ('west', 'south', 'east', 'north', 'half_m')
            if all(old.get(k) == meta.get(k) for k in keys):
                shutil.copy2(legacy_png, out / f'{crop}.png')
                count += 1
                print(crop, 'legacy same-extent', flush=True)
        continue
    west,south,east,north=meta['west'],meta['south'],meta['east'],meta['north']
    xs,ys=tr.transform([west,east],[south,north])
    left,right=min(xs),max(xs); bottom,top=min(ys),max(ys)
    with rasterio.open(src_path) as src:
        win=rasterio.windows.from_bounds(left,bottom,right,top,transform=src.transform)
        win=win.round_offsets().round_lengths()
        arr=src.read(1,window=win)
        if arr.size==0: continue
        lo,hi=np.percentile(arr[np.isfinite(arr)],[2,98]) if np.isfinite(arr).any() else (0,1)
        if hi<=lo: hi=lo+1
        img=np.clip((arr-lo)/(hi-lo)*255,0,255).astype(np.uint8)
        img=cv2.resize(img,(1024,1024),interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(out/f'{crop}.png'),img)
        count+=1
        print(crop,src.shape,win,flush=True)
print('wrote',count)
