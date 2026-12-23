#!/usr/bin/env python3
# coding: utf-8
"""FD-THERMAL V1.5 | source-level, raw HDF4 QC evidence, not scientific recovery estimation.

Usage: supply a native --hdf file, --lon, and --lat.

Requires numpy, pyhdf. No GEE, satellite model or training required.
"""
from __future__ import annotations
import argparse, csv, json, math, re
from pathlib import Path
import numpy as np

R = 6371007.181  # MODIS sinusoidal spherical radius, metres
TILE_W = 2 * math.pi * R / 36
PX = TILE_W / 1200
X_MIN = -math.pi * R
Y_MAX = math.pi * R / 2
FILL_VIEW = 255


def tile_pixel(lon, lat):
    latr, lonr = math.radians(lat), math.radians(lon)
    x = R * lonr * math.cos(latr)
    y = R * latr
    h = math.floor((x - X_MIN) / TILE_W)
    v = math.floor((Y_MAX - y) / TILE_W)
    c = math.floor((x - X_MIN - h * TILE_W) / PX)
    r = math.floor((Y_MAX - v * TILE_W - y) / PX)
    return int(h), int(v), int(r), int(c)


def pixel_lonlat(h, v, row, col):
    x = X_MIN + h * TILE_W + (col + 0.5) * PX
    y = Y_MAX - v * TILE_W - (row + 0.5) * PX
    lat = math.degrees(y / R)
    lon = math.degrees(x / (R * math.cos(math.radians(lat))))
    return lon, lat


def dist_m(lon1, lat1, lon2, lat2):
    la1, la2 = map(math.radians, (lat1, lat2))
    dlo = math.radians(lon2 - lon1)
    dla = la2 - la1
    aa = math.sin(dla / 2)**2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2)**2
    return 2 * R * math.asin(min(1.0, math.sqrt(aa)))


def unpack_sds(hdf_path):
    # Prefer pyhdf when available; fall back to installed HDF4 shared library on Linux.
    try:
        from pyhdf.SD import SD, SDC
        h = SD(str(hdf_path), SDC.READ)
        data, attrs = {}, {}
        for name in ('LST_Night_1km', 'QC_Night', 'Night_view_time',
                     'LST_Day_1km', 'QC_Day', 'Day_view_time'):
            ds = h.select(name)
            data[name] = np.asarray(ds.get())
            attrs[name] = {k: str(v) for k, v in ds.attributes().items()}
            ds.endaccess()
        h.end()
        return data, attrs
    except ImportError:
        import ctypes as C
        import ctypes.util
        libname = (ctypes.util.find_library('mfhdfalt') or 'libmfhdfalt.so')
        try:
            lib=C.CDLL(libname)
        except OSError as exc:
            raise SystemExit('Install pyhdf (Windows/macOS) or system libmfhdfalt (Linux)') from exc
        i32=C.c_int32
        signatures=[('SDstart',[C.c_char_p,i32]),('SDnametoindex',[i32,C.c_char_p]),
          ('SDselect',[i32,i32]),('SDgetinfo',[i32,C.c_char_p,C.POINTER(i32),C.POINTER(i32),C.POINTER(i32),C.POINTER(i32)]),
          ('SDreaddata',[i32,C.POINTER(i32),C.POINTER(i32),C.POINTER(i32),C.c_void_p]),
          ('SDendaccess',[i32]),('SDend',[i32])]
        for k,args in signatures:
            f=getattr(lib,k);f.argtypes=args;f.restype=i32
        fid=lib.SDstart(str(hdf_path).encode(),1)
        if fid<0:raise OSError('Cannot open HDF4 file')
        data,attrs={},{}
        for name in ('LST_Night_1km','QC_Night','Night_view_time',
                     'LST_Day_1km','QC_Day','Day_view_time'):
            sid=lib.SDselect(fid,lib.SDnametoindex(fid,name.encode()))
            rank=i32();dims=(i32*32)();typ=i32();nattr=i32();buf=C.create_string_buffer(256)
            assert lib.SDgetinfo(sid,buf,C.byref(rank),dims,C.byref(typ),C.byref(nattr))==0
            assert rank.value==2 and tuple(dims[:2])==(1200,1200)
            dtype={21:np.uint8,23:np.uint16}[typ.value]
            arr=np.empty(tuple(dims[:2]),dtype=dtype)
            pos=(i32*2)(0,0);count=(i32*2)(1200,1200)
            assert lib.SDreaddata(sid,pos,None,count,arr.ctypes.data_as(C.c_void_p))==0
            assert lib.SDendaccess(sid)==0
            data[name]=arr;attrs[name]={'native_hdf_datatype':typ.value,'native_shape':[1200,1200]}
        lib.SDend(fid)
        return data,attrs


def inspect_granule(hdf, lon, lat, radius, outfile):
    hdf = Path(hdf)
    m = re.search(r'^(MOD|MYD)11A1\.A(\d{7})\.h(\d{2})v(\d{2})\.061\.', hdf.name)
    if not m:
        raise ValueError('Expected native MOD11A1/MYD11A1 Collection 6.1 HDF filename: '+hdf.name)
    source, daycode, h, v = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    hh, vv, row, col = tile_pixel(lon, lat)
    if (hh, vv) != (h, v):
        raise ValueError(f'Chosen point belongs to h{hh:02d}v{vv:02d}, but file is h{h:02d}v{v:02d}')
    data, attrs = unpack_sds(hdf)
    for n, a in data.items():
        if a.shape != (1200, 1200):
            raise ValueError(f'{n}: expected native 1200 x 1200 SDS, got {a.shape}')

    # A radius plus margin is used; actual inclusion is decided by great-circle distance.
    margin = int(math.ceil(radius / PX)) + 5
    pixrows = np.arange(max(0, row-margin), min(1200, row+margin+1))
    pixcols = np.arange(max(0, col-margin), min(1200, col+margin+1))
    rows = []
    for rr in pixrows:
        for cc in pixcols:
            plon, plat = pixel_lonlat(h, v, int(rr), int(cc))
            dd = dist_m(lon, lat, plon, plat)
            if dd > radius:
                continue
            rec = dict(product=source+'11A1', date_yyyyddd=daycode, granule=hdf.name,
                       tile=f'h{h:02d}v{v:02d}', native_row_0based=int(rr),
                       native_col_0based=int(cc), pixel_lon=round(plon, 9),
                       pixel_lat=round(plat, 9), distance_to_P1_m=round(dd, 1))
            for period in ('Night', 'Day'):
                lst_raw = int(data[f'LST_{period}_1km'][rr, cc])
                qc_raw = int(data[f'QC_{period}'][rr, cc])
                view_raw = int(data[f'{period}_view_time'][rr, cc])
                valid = 7500 <= lst_raw <= 65535
                k = period.lower()
                rec.update({f'{k}_lst_raw': lst_raw, f'{k}_lst_valid': int(valid),
                            f'{k}_lst_C': round(lst_raw * .02 - 273.15, 5) if valid else '',
                            f'{k}_qc_raw_byte': qc_raw, f'{k}_qc_mandatory_bits': qc_raw & 3,
                            f'{k}_qc_raw_zero_and_lst_valid': int(qc_raw == 0 and valid),
                            f'{k}_view_raw': view_raw,
                            f'{k}_view_local_hour': round(view_raw * .1, 2) if view_raw != FILL_VIEW else ''})
            rows.append(rec)
    if not rows:
        raise ValueError('No native pixel centre within requested radius')
    outfile = Path(outfile); outfile.mkdir(parents=True, exist_ok=True)
    with (outfile/'FD_V15_HDF_NATIVE_PIXEL_TABLE.csv').open('w', newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Select deterministic representative samples from three *different* categories.
    selection = []
    taken = set()
    candidate_groups = [
      ('NIGHT_QC_RAW_0_AND_LST', lambda z: z['night_qc_raw_zero_and_lst_valid']==1, 6),
      ('NIGHT_QC_BITS_01_AND_LST', lambda z: z['night_qc_mandatory_bits']==1 and z['night_lst_valid']==1, 3),
      ('NIGHT_QC_BITS_10_AND_NO_LST', lambda z: z['night_qc_mandatory_bits']==2 and z['night_lst_valid']==0, 3),
    ]
    for label, pred, n in candidate_groups:
        matched = sorted((z for z in rows if pred(z)), key=lambda z:z['distance_to_P1_m'])
        for z in matched[:n]:
            key=(z['native_row_0based'],z['native_col_0based'])
            if key not in taken:
                selection.append((label,z));taken.add(key)
    # Always include P1 centre's nearest native pixel, even if it is not representative.
    center = min(rows,key=lambda z:z['distance_to_P1_m'])
    if (center['native_row_0based'],center['native_col_0based']) not in taken:
        selection.insert(0, ('P1_NEAREST_PIXEL',center))
    with (outfile/'FD_V15_SOURCE_SELECTED_PIXELS.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['sample_group']+list(rows[0].keys()));w.writeheader()
        for group,z in selection:w.writerow(dict(sample_group=group,**z))

    # Generate a same-pixel Earth Engine query, *without* reconstructing missing QC.
    pts = [{'name':f'{group}_{i:02d}', 'lon':z['pixel_lon'], 'lat':z['pixel_lat'],
            'native_row':z['native_row_0based'],'native_col':z['native_col_0based'],
            'source_qc':z['night_qc_raw_byte'],'source_lst':z['night_lst_raw']}
           for i,(group,z) in enumerate(selection)]
    templ = r'''/** FD-THERMAL V1.5 | SOURCE-GEE SAME-PIXEL CROSSCHECK (no QA fill) */
var PTS = __POINTS__;
var sensor = '__SENSOR__';
var targetDate = '__DATE__';
var col = ee.ImageCollection('MODIS/061/'+sensor)
  .filterDate(targetDate,ee.Date(targetDate).advance(1,'day'));
print('Image count; must be 1',col.size());
var im = ee.Image(col.first());
var qc = im.select('QC_Night');
var lst = im.select('LST_Night_1km');
var projection = lst.projection();
print('LST native projection',projection);
var records = ee.FeatureCollection(PTS.map(function(p){
  var point = ee.Geometry.Point([p.lon, p.lat]);
  var combined = ee.Image.cat([
    lst.toInt32().unmask(-9999).rename('gee_lst_raw_or_sentinel'),
    qc.toInt16().unmask(-9999).rename('gee_qc_raw_or_sentinel'),
    lst.mask().rename('gee_lst_mask'),
    qc.mask().rename('gee_qc_mask'),
    im.select('Night_view_time').toInt16().unmask(-9999).rename('gee_view_time_raw_or_sentinel')
  ]);
  var vals=combined.reduceRegion({reducer:ee.Reducer.first(),geometry:point,
    crs:projection, scale:projection.nominalScale(),maxPixels:10000});
  return ee.Feature(point,vals).set({sample_group:p.name,
    source_native_row:p.native_row,source_native_col:p.native_col,
    source_qc_raw:p.source_qc,source_lst_raw:p.source_lst});
}));
print('Source vs GEE native pixel', records);
var ENABLE_EXPORT_TASK_CREATION = false;
if (ENABLE_EXPORT_TASK_CREATION) Export.table.toDrive({collection:records,
  description:'FD_V15_'+sensor+'_SAME_PIXEL_SOURCE_COMPARE',fileFormat:'CSV'});
'''
    js = templ.replace('__POINTS__', json.dumps(pts,ensure_ascii=False)) \
        .replace('__SENSOR__',source+'11A1') \
        .replace('__DATE__',f'{daycode[:4]}-{__import__("datetime").datetime.strptime(daycode,"%Y%j").strftime("%m-%d")}')
    (outfile/'FD_V15_GEE_NATIVE_SAME_PIXEL_CROSSCHECK.js').write_text(js,encoding='utf-8')

    summary={
        'source_hdf': hdf.name, 'source_origin':'NASA native HDF4',
        'source_granule_collection':'061', 'site_lon':lon, 'site_lat':lat,
        'radius_m':radius, 'tile':f'h{h:02d}v{v:02d}',
        'nearest_pixel_native_row_0based':row, 'nearest_pixel_native_col_0based':col,
        'pixels_8km':len(rows),
        'night_lst_valid':sum(z['night_lst_valid'] for z in rows),
        'night_raw_qc_zero_with_lst':sum(z['night_qc_raw_zero_and_lst_valid'] for z in rows),
        'night_bits_01_with_lst':sum(z['night_qc_mandatory_bits']==1 and z['night_lst_valid']==1 for z in rows),
        'night_bits_10_without_lst':sum(z['night_qc_mandatory_bits']==2 and z['night_lst_valid']==0 for z in rows),
        'day_lst_valid':sum(z['day_lst_valid'] for z in rows),
        'source_qc0_exists_with_valid_night_lst': any(z['night_qc_raw_zero_and_lst_valid'] for z in rows),
        'source_metadata_attributes':attrs,
        'gee_same_pixel_test':'NOT_RUN: run generated JS in GEE; test native QC mask and source-to-GEE pixel identity',
        'scientific_status':'QA_VERIFICATION_ONLY, NOT FD_THERMAL SCIENCE_GO'}
    (outfile/'FD_V15_SOURCE_AUDIT_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='source_metadata_attributes'},ensure_ascii=False,indent=2))
    print(f'OUTPUT: {outfile.resolve()}')
    return summary


def main():
    p=argparse.ArgumentParser(description='Independent native MOD11A1/MYD11A1 HDF4 QA raw-byte check')
    p.add_argument('--hdf',required=True,help='Downloaded native NASA MOD11A1/MYD11A1.061 HDF4 file')
    p.add_argument('--lon',type=float,required=True)
    p.add_argument('--lat',type=float,required=True)
    p.add_argument('--radius-m',type=float,default=8000)
    p.add_argument('--out',default='FD_V15_HDF_SOURCE_RESULTS')
    a=p.parse_args()
    inspect_granule(a.hdf,a.lon,a.lat,a.radius_m,a.out)

if __name__=='__main__': main()
