#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lossless2016 split-band merge, all-pixel bitwise QC and annual registration.

python V42_MERGE_AND_QC_2016.py --part1 ...P001_P036.tif --part2 ...P037_P073.tif
Only actual supplied parts are accepted. No interpolation, reaggregation or GEE.
"""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'code'))
from common_v42 import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--part1',required=True);ap.add_argument('--part2',required=True);args=ap.parse_args()
    inputs=[Path(args.part1).resolve(),Path(args.part2).resolve()]
    if inputs[0]==inputs[1] or not all(p.is_file() for p in inputs):raise ValueError('Two distinct real part files required.')
    destination=OUT/'derived/2016';destination.mkdir(parents=True,exist_ok=True)
    output=destination/'V42_ERA5_NATIVE_2016_MERGED.tif'
    if output.exists() or (OUT/'qc/year=2016/QC_COMPLETE.json').exists():raise RuntimeError('Existing2016 result protected; no overwrite or repeat merge.')
    reference=json.loads((OUT/'V42_RASTER_SPATIAL_REFERENCE.json').read_text(encoding='utf-8'))
    sources=[];indices={}
    try:
        for part,p in enumerate(inputs):
            src=rasterio.open(p);sources.append(src);expected=BANDS[:396] if part==0 else BANDS[396:]
            assert list(src.descriptions)==expected and src.count==len(expected),'Part names/order must be p001..036(396) andp037..073(407).'
            assert src.crs.to_epsg()==4326 and set(src.dtypes)=={'float64'} and all(v==-9999 for v in src.nodatavals)
            assert src.width==reference['width'] and src.height==reference['height'] and np.allclose(list(src.transform)[:6],reference['transform'],atol=1e-9,rtol=0),'Native extent/alignment must match accepted annual files.'
            for i,name in enumerate(expected,1):
                if name in indices:raise ValueError('Overlapping part band keys.')
                indices[name]=(part,i)
        assert set(indices)==set(BANDS)
        profile=sources[0].profile.copy();profile.update(driver='GTiff',count=803,dtype='float64',nodata=-9999,compress='lzw',predictor=3,tiled=True,blockxsize=128,blockysize=128,interleave='band',bigtiff='IF_SAFER')
        partial=destination/'V42_ERA5_NATIVE_2016_MERGED.partial.tif'
        if partial.exists():raise RuntimeError('Partial merge exists; preserve and investigate it before retry.')
        with rasterio.open(partial,'w',**profile) as dst:
            for j,name in enumerate(BANDS,1):
                part,i=indices[name];a=sources[part].read(i);dst.write(a,j);dst.set_band_description(j,name)
        rows=[]
        with rasterio.open(partial) as merged:
            for j,name in enumerate(BANDS,1):
                part,i=indices[name];a=sources[part].read(i);b=merged.read(j)
                equal=np.array_equal(a.view('uint64'),b.view('uint64'))
                rows.append(dict(band=name,merged_band_index=j,input_file=str(inputs[part]),input_band_index=i,pixels=a.size,source_values_sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest(),merged_values_sha256=hashlib.sha256(b.tobytes(order='C')).hexdigest(),bitwise_different_pixels=int((a.view('uint64')!=b.view('uint64')).sum()),status='PASS' if equal else 'STOP'))
        save(pd.DataFrame(rows),'V42_2016_MERGE_ALL_PIXEL_QC.csv')
        if not all(r['status']=='PASS' for r in rows):raise RuntimeError('Merge differs from real part values; partial retained, no registration.')
        # Move only a new derived file insideV42; raw parts stay untouched.
        partial.rename(output)
        q=qc_annual(output,2016)
        if q['status']!='PASS':raise RuntimeError('Merged2016 annual QC failed; source parts and audit retained.')
        refresh_tables()
        jwrite(dict(status='REAL2016_MERGE_AND_ALL_PIXEL_QC_PASS',completed_utc=now(),inputs=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in inputs],output=str(output),output_sha256=sha(output),bands=803,bitwise_different_pixels=0,interpolation=False,pentad_reaggregation=False,other_years_rescanned=False,cloud_tasks_started=0),OUT/'V42_2016_MERGE_COMPLETE.json')
        print('2016 merged and registered;803bands bitwise identical; previously accepted years were not rescanned.')
        print(output)
    finally:
        for src in sources:src.close()

if __name__=='__main__':main()
