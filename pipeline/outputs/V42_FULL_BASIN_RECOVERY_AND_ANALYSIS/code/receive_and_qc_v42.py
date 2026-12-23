# -*- coding: utf-8 -*-
"""Receive actual archive safely; register and QC annual rasters exactly once."""
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[4]))
import release_config as _fd_config

from common_v42 import *
from zipfile import ZipFile,is_zipfile
import re,shutil

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'V42_RECEIPT_COMPLETE.json').exists():raise RuntimeError('Receipt already completed; successful annual files are preserved. Use refresh after new2016 only.')
    candidates=[_fd_config.local_path('hydrology_archive')]
    if not is_zipfile(candidates[0]):raise RuntimeError('Supply the authorized hydrology ZIP in inputs.hydrology_archive.')
    archive=candidates[0];zipstat=archive.stat();zipsha=sha(archive);stage=ROOT/'data/v42_hydrology_staging'/archive.stem;stage.mkdir(parents=True,exist_ok=True)
    initial=[]
    for p in V40.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:initial.append(dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p)))
    save(pd.DataFrame(initial),'V42_V40_BEFORE_PRESERVATION.csv')
    entries=[]
    with ZipFile(archive) as z:
        if shutil.disk_usage(stage).free<sum(i.file_size for i in z.infolist())+512*1024**2:raise RuntimeError('Insufficient staging disk space.')
        for i,info in enumerate(z.infolist()):
            if info.is_dir():continue
            relative=Path(info.filename)
            if relative.is_absolute() or '..' in relative.parts or ':' in info.filename:raise RuntimeError('Unsafe archive path.')
            target=(stage/relative).resolve()
            if stage.resolve() not in target.parents:raise RuntimeError('Archive path escapes staging.')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise RuntimeError('Staging target exists; no overwrite. Review previous partial receipt explicitly.')
            h=hashlib.sha256()
            with z.open(info) as src,target.open('xb') as dst:
                for b in iter(lambda:src.read(4*1024*1024),b''):dst.write(b);h.update(b)
            assert target.stat().st_size==info.file_size
            entries.append(dict(archive=str(archive),archive_sha256=zipsha,relative_path=info.filename,path=str(target),bytes=info.file_size,zip_crc32=f'{info.CRC:08x}',sha256=h.hexdigest(),zip_crc_validation='PASS_BY_ZIPFILE_COMPLETE_READ'))
            print('EXTRACTED',i+1,info.filename,flush=True)
    save(pd.DataFrame(entries),'V42_ARCHIVE_ENTRY_MANIFEST.csv')
    # Actual cloud grid adopts already-confirmed basin identity, in V42 only.
    gp=stage/'V40_GRID_MANIFEST_CRS_FIXED.csv';g=pd.read_csv(gp);old=pd.read_csv(V40/'V40_FULL_BASIN_GRID_MANIFEST.csv')
    assert len(g)==_fd_config.expected("intersecting_cells") and g.site_id.is_unique and set(g.site_id)==set(old.site_id)
    assert set(g.boundary_source)=={_fd_config.value('basin_asset_id')} and set(g.source_crs)=={'EPSG:4326'} and g.land_valid_support.isin([0,1]).all()
    for tr in g.native_transform.unique():assert np.allclose(json.loads(tr),TRANSFORM,atol=1e-9,rtol=0)
    co=g[['site_id','lon','lat']].merge(old[['site_id','lon','lat']],on='site_id',validate='one_to_one',suffixes=('_actual','_V40'));assert np.allclose(co[['lon_actual','lat_actual']],co[['lon_V40','lat_V40']],atol=1e-8,rtol=0)
    g=g.merge(old[['site_id','pilot_group','temperature_access','footprint_wkt']],on='site_id',validate='one_to_one');g['V42_source_grid_file']=str(gp);g['V42_source_grid_sha256']=sha(gp);g['V42_grid_gate']='ACTUAL_EXPORTED_NATIVE_GRID_CONFIRMED'
    save(g.sort_values(['native_row','native_column']),'V42_FULL_BASIN_GRID_MANIFEST.csv')
    import geopandas as gpd
    boundaries=[];geometries=[]
    for bp in sorted(stage.glob('*.geojson*')):
        raw=json.loads(bp.read_text(encoding='utf-8'));assert raw['type']=='FeatureCollection' and all(f['properties'].get('asset')==_fd_config.value('basin_asset_id') for f in raw['features'])
        b=gpd.read_file(bp).to_crs(4326);assert b.is_valid.all();u=b.geometry.union_all();geometries.append(u)
        boundaries.append(dict(path=str(bp),sha256=sha(bp),features=len(b),geometry_valid=True,area6933_km2=float(gpd.GeoSeries([u],crs=4326).to_crs(6933).area.iloc[0]/1e6),bbox=json.dumps(list(u.bounds))))
    assert len(geometries)==2
    delta=gpd.GeoSeries([geometries[0].symmetric_difference(geometries[1])],crs=4326).to_crs(6933).area.iloc[0]/1e6
    for a in boundaries:a['two_exports_symmetric_difference_km2']=float(delta)
    save(pd.DataFrame(boundaries),'V42_BOUNDARY_FILE_QC.csv')
    jwrite(dict(status='ACTUAL_GRID_ADOPTED_IN_V42_ONLY',grids=len(g),snapshot_soil_supported_grids=int(g.land_valid_support.sum()),all96_site_ids_preserved=True,actual_boundary_exports=boundaries,temperature_labels_read=False,V40_not_modified=True),OUT/'V42_GRID_ADOPTION.json')
    files=[]
    for e in entries:
        m=re.fullmatch(r'V40_ERA5_NATIVE_(20\d{2})\.tif',Path(e['path']).name,re.I)
        if m:files.append((int(m.group(1)),e))
    assert len({y for y,e in files})==len(files)
    for year,e in sorted(files):qc_annual(e['path'],year,e['sha256'])
    q=refresh_tables()
    jwrite(dict(status='ACTUAL_ARCHIVE_RECEIPT_AND_QC_COMPLETE',completed_utc=now(),archive=str(archive),archive_sha256=zipsha,archive_bytes=zipstat.st_size,archive_mtime_ns=zipstat.st_mtime_ns,entries=len(entries),annual_files=len(files),passed_years=q.loc[q.status.eq('PASS'),'year'].tolist(),failed_years=q.loc[q.status.eq('FAIL'),'year'].tolist(),missing_years=q.loc[q.status.eq('MISSING'),'year'].tolist(),grid_n=len(g),snapshot_soil_support_n=int(g.land_valid_support.sum()),full24_database='READY' if q.status.eq('PASS').all() else 'PENDING',full_basin_events='NOT_RELEASED',BLIND_temperature_reads=0,cloud_tasks_started=0),OUT/'V42_RECEIPT_COMPLETE.json')
    print(q[['year','status','band_count']].to_string(index=False),flush=True)

if __name__=='__main__':main()
