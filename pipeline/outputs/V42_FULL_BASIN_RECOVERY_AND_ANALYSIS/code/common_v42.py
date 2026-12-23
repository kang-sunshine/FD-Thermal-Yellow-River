# -*- coding: utf-8 -*-
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys,os
import numpy as np,pandas as pd,rasterio

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
V40=ROOT/'outputs/V40_FULL_BASIN_HYDROLOGY'
VARS=['sm0_7','sm7_28','sm28_100','t2m_C','precip5_mm']
FIELDS=VARS+['n_'+v for v in VARS]+['n_daily_images']
BANDS=[f'p{p:03d}_{v}' for p in range(1,74) for v in FIELDS]
TRANSFORM=[.1,0,-180.05,0,-.1,90.05]
ASSET = None  # Read the caller's authorized asset only when validating source metadata.
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def jwrite(x,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')
def save(d,n):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);d.to_csv(p,index=False)
def grid():return pd.read_csv(OUT/'V42_FULL_BASIN_GRID_MANIFEST.csv')
def starts(year):
    ref=pd.date_range('2001-01-01',periods=73,freq='5D')
    return [pd.Timestamp(year=int(year),month=d.month,day=d.day).strftime('%Y-%m-%d') for d in ref]
def frozen():
    import importlib.util
    p=OUT/'references/FD_P2_C_EVENT_INVENTORY.py';spec=importlib.util.spec_from_file_location('V42_unchanged_V3_detector',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def source_table():return pd.read_csv(OUT/'V42_ANNUAL_FILE_INVENTORY.csv')

def qc_annual(path,year,recorded_sha=None):
    """Actual full-band read; cache immutable successful QC, never reaggregate pentads."""
    path=Path(path).resolve();dest=OUT/f'qc/year={year}';dest.mkdir(parents=True,exist_ok=True);done=dest/'QC_COMPLETE.json'
    st=path.stat()
    if done.exists():
        prev=json.loads(done.read_text(encoding='utf-8'))
        if str(path)!=prev['path'] or st.st_size!=prev['bytes'] or st.st_mtime_ns!=prev['mtime_ns']:raise RuntimeError(f'{year}: successful source metadata changed; preserve prior QC and review.')
        if recorded_sha and recorded_sha!=prev['sha256']:raise RuntimeError('Source SHA mismatch')
        print('QC_CACHE_REUSE_NO_RESCAN',year,flush=True);return prev
    digest=recorded_sha or sha(path);g=grid();errors=[];missing=[]
    with rasterio.open(path) as src:
        descriptions=list(src.descriptions);t=src.transform
        def ck(name,ok):
            if not ok:errors.append(name)
        ck('803_BANDS',src.count==803);ck('EXACT_BAND_NAMES_AND_ORDER',descriptions==BANDS)
        for name in BANDS:
            if name not in descriptions:missing.append(dict(year=year,path=str(path),issue='MISSING_BAND',band=name))
        for name in descriptions:
            if name not in BANDS:missing.append(dict(year=year,path=str(path),issue='EXTRA_OR_ABNORMAL_BAND',band=name))
        ck('CRS_EPSG4326',src.crs is not None and src.crs.to_epsg()==4326)
        ck('NATIVE_0_1_NO_ROTATION',abs(t.a-.1)<1e-9 and abs(t.e+.1)<1e-9 and abs(t.b)<1e-12 and abs(t.d)<1e-12)
        ck('GLOBAL_NATIVE_ORIGIN',abs((t.c+180.05)/.1-round((t.c+180.05)/.1))<1e-6 and abs((90.05-t.f)/.1-round((90.05-t.f)/.1))<1e-6)
        ck('NODATA_MINUS9999',all(v==-9999 for v in src.nodatavals));ck('ALL_FLOAT64',set(src.dtypes)=={'float64'})
        rr,cc=rasterio.transform.rowcol(t,g.lon.to_numpy(),g.lat.to_numpy());rr=np.asarray(rr);cc=np.asarray(cc)
        coverage=(rr>=0)&(cc>=0)&(rr<src.height)&(cc<src.width);ck('ALL_BASIN_GRID_CENTERS_COVERED',coverage.all())
        if coverage.all():
            xs,ys=rasterio.transform.xy(t,rr,cc);coorderr=float(max(np.max(abs(np.asarray(xs)-g.lon)),np.max(abs(np.asarray(ys)-g.lat))))
            ck('NATIVE_CENTERS_MATCH_MANIFEST',coorderr<1e-8)
        else:coorderr=np.nan
        meta=dict(width=src.width,height=src.height,crs=str(src.crs),transform=list(t)[:6],bounds=list(src.bounds),band_count=src.count,nodata=src.nodata,dtypes=sorted(set(src.dtypes)),max_center_coordinate_error=coorderr)
        # Reading all bands also verifies compressed blocks are readable. Values
        # remain exactly as downloaded, including negative precipitation.
        raw=src.read();finite=np.isfinite(raw);nodata=raw==-9999
        ck('NO_UNCODED_NONFINITE',not (np.logical_not(finite)&~nodata).any())
        stats=[]
        if not errors:
            a=raw[:,rr,cc];valid=a!=-9999;land=g.land_valid_support.eq(1).to_numpy();ng=len(g)
            soil_ok=np.ones(ng,bool);hydro_ok=np.ones(ng,bool);negprec=0;minprec=np.inf;maxprec=-np.inf
            for p in range(1,74):
                o=(p-1)*11;values=a[o:o+5];counts=a[o+5:o+11]
                ck(f'P{p:03d}_IMAGE_COUNT5',np.all(counts[5]==5))
                ck(f'P{p:03d}_SUPPORT_COUNT_DOMAINS',np.all((counts>=0)&(counts<=5)&(counts==np.floor(counts))))
                have=(values!=-9999)&np.isfinite(values);soil=have[:3].all(axis=0)&(counts[:3]==5).all(axis=0);hydro=have.all(axis=0)&(counts[:5]==5).all(axis=0)
                ck(f'P{p:03d}_SOIL_PHYSICAL_RANGE',not (have[:3]&((values[:3]<0)|(values[:3]>1))).any())
                # Incomplete snapshot land support is a data-QC failure; zero
                # snapshot support is retained and separately classified.
                ck(f'P{p:03d}_SUPPORTED_LAND_COMPLETE',soil[land].all())
                ck(f'P{p:03d}_SUPPORTED_LAND_HYDROTHERMAL_COMPLETE',hydro[land].all())
                soil_ok&=soil;hydro_ok&=hydro
                vv=values[4][have[4]]
                if len(vv):negprec+=int((vv<0).sum());minprec=min(minprec,float(vv.min()));maxprec=max(maxprec,float(vv.max()))
            for i,name in enumerate(BANDS):
                whole=raw[i];wv=whole[(whole!=-9999)&np.isfinite(whole)];bv=a[i][valid[i]&np.isfinite(a[i])]
                stats.append(dict(year=year,band_index=i+1,band=name,whole_raster_pixels=whole.size,whole_raster_nodata=int((whole==-9999).sum()),whole_raster_min=wv.min() if len(wv) else np.nan,whole_raster_max=wv.max() if len(wv) else np.nan,basin_grid_pixels=ng,basin_grid_nodata=int((~valid[i]).sum()),basin_min=bv.min() if len(bv) else np.nan,basin_max=bv.max() if len(bv) else np.nan))
            pd.DataFrame(stats).to_csv(dest/'BAND_QC.csv',index=False)
            sup=g[['site_id','pilot_group','land_valid_support']].copy();sup['year']=year;sup['all73_soil_complete']=soil_ok;sup['all73_hydrothermal_complete']=hydro_ok;sup.to_csv(dest/'GRID_YEAR_SUPPORT.csv',index=False)
            pilot=pd.read_csv(ROOT/'outputs/V38_EVENT_REFERENCE_AND_SPATIAL_ANALYSIS_ONLY/V38_96_SITE_RELATIONSHIP.csv');idx=g.reset_index().set_index('site_id')['index'].reindex(pilot.site_id).to_numpy();assert len(idx)==96 and np.isfinite(idx).all();idx=idx.astype(int)
            z=pd.DataFrame({'site_id':np.repeat(pilot.site_id.to_numpy(),73),'year':year,'pentad':np.tile(np.arange(1,74),96),'pentad_start':np.tile(starts(year),96)})
            for vi,v in enumerate(FIELDS):z[v]=a[np.arange(vi,803,11)[:,None],idx[None,:]].T.ravel()
            z.to_parquet(dest/'PILOT96_ACTUAL_VALUES.parquet',index=False)
            meta.update(snapshot_supported_grids=int(land.sum()),all73_soil_complete_grids=int(soil_ok.sum()),all73_hydrothermal_complete_grids=int(hydro_ok.sum()),incomplete_supported_land_grids=int((land&~soil_ok).sum()),negative_precip_basin_records=negprec,min_precip5_mm=minprec,max_precip5_mm=maxprec,all73_n_daily_images5=True)
    spatial_ref=OUT/'V42_RASTER_SPATIAL_REFERENCE.json'
    if spatial_ref.exists():
        ref=json.loads(spatial_ref.read_text(encoding='utf-8'))
        if meta['width']!=ref['width'] or meta['height']!=ref['height'] or not np.allclose(meta['transform'],ref['transform'],atol=1e-9,rtol=0):errors.append('CROSS_YEAR_RASTER_EXTENT_OR_ALIGNMENT')
    elif not errors:jwrite(dict(year=year,width=meta['width'],height=meta['height'],transform=meta['transform'],crs=meta['crs'],bounds=meta['bounds']),spatial_ref)
    result=dict(year=year,path=str(path),bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=digest,status='PASS' if not errors else 'FAIL',failures=errors,missing_or_extra_bands=missing,metadata=meta,actual_bands_read=meta['band_count'],completed_utc=now(),raw_values_modified=False,pentad_values_recomputed=False)
    jwrite(result,done)
    print('ACTUAL_YEAR_QC',year,result['status'],'soil_complete',meta.get('all73_soil_complete_grids'),'failures',len(errors),flush=True)
    return result

def refresh_tables():
    results=[];missing=[];inventory=[];band=[]
    for y in range(2001,2025):
        f=OUT/f'qc/year={y}/QC_COMPLETE.json'
        if not f.exists():
            results.append(dict(year=y,status='MISSING',path='',band_count=0,failures='ANNUAL_FILE_NOT_RETURNED'))
            missing.append(dict(year=y,path='',issue='MISSING_ANNUAL_FILE',band='ALL803',missing_band_count=803));continue
        a=json.loads(f.read_text(encoding='utf-8'));meta=a['metadata'];inventory.append(dict(year=y,path=a['path'],bytes=a['bytes'],mtime_ns=a['mtime_ns'],sha256=a['sha256'],qc_status=a['status'],source_record=str(f)))
        results.append(dict(year=y,status=a['status'],path=a['path'],band_count=meta['band_count'],width=meta['width'],height=meta['height'],crs=meta['crs'],transform=json.dumps(meta['transform']),nodata=meta['nodata'],dtype=';'.join(meta['dtypes']),all73_soil_complete_grids=meta.get('all73_soil_complete_grids'),all73_hydrothermal_complete_grids=meta.get('all73_hydrothermal_complete_grids'),snapshot_supported_grids=meta.get('snapshot_supported_grids'),negative_precip_basin_records=meta.get('negative_precip_basin_records'),min_precip5_mm=meta.get('min_precip5_mm'),max_precip5_mm=meta.get('max_precip5_mm'),max_center_coordinate_error=meta['max_center_coordinate_error'],failures=';'.join(a['failures'])))
        missing+=a['missing_or_extra_bands']
        bp=f.parent/'BAND_QC.csv'
        if bp.exists():band.append(pd.read_csv(bp))
    # Revisions preserve previous tables. Passed annual checkpoints are reused.
    archive=OUT/'table_revisions';archive.mkdir(exist_ok=True);tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for name in ['V42_ANNUAL_FILE_INVENTORY.csv','V42_ANNUAL_FILE_QC.csv','V42_MISSING_YEARS_AND_BANDS.csv']:
        p=OUT/name
        if p.exists():(archive/(tag+'_'+name)).write_bytes(p.read_bytes())
    save(pd.DataFrame(inventory),'V42_ANNUAL_FILE_INVENTORY.csv');save(pd.DataFrame(results),'V42_ANNUAL_FILE_QC.csv');save(pd.DataFrame(missing,columns=['year','path','issue','band','missing_band_count']),'V42_MISSING_YEARS_AND_BANDS.csv')
    if band:save(pd.concat(band,ignore_index=True),'V42_ALL_BAND_VALUE_AND_SUPPORT_QC.csv')
    frames=[pd.read_parquet(p) for p in sorted((OUT/'qc').glob('year=*/PILOT96_ACTUAL_VALUES.parquet')) if json.loads((p.parent/'QC_COMPLETE.json').read_text(encoding='utf-8'))['status']=='PASS']
    if frames:pd.concat(frames,ignore_index=True).to_parquet(OUT/'V42_PILOT96_ACTUAL_VALUES_AVAILABLE_YEARS.parquet',index=False)
    return pd.DataFrame(results)
